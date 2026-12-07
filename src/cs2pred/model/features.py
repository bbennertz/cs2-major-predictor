"""Strictly pre-match features per (match, team, map).

Everything is computed from append-only, day-indexed histories; a lookup for a match on calendar day D (UTC)
only ever sees entries with day < D (``bisect_left``), so a match never sees its own series nor other series of
the same day.  The Elo pass is sequential, but the *stored* Elo values are only read through the same day
lookup.  Autoregressive features (lagged residuals / raw outcomes) use the Elo expectation that was valid
immediately before each past map, i.e. they are walk-forward by construction.

See CONTRACTS.md (features_team_map.parquet) for the column list.
"""
from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
PROC = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"

MAJOR_EVENT_IDS = (8302, 9303, 9304)
SHARE_SLOPE = 0.2  # expected round share = 0.5 + SHARE_SLOPE * (P(map) - 0.5)  (fixed constant, ~DP slope)


@dataclass(frozen=True)
class FeatureParams:
    elo_k: float = 24.0
    elo_k_map: float = 16.0
    elo_scale: float = 400.0
    elo_init: float = 1500.0
    warm_k_mult: float = 1.0  # warm-up series: K * sqrt(n_maps) * mult, outcome = map share
    form_n: int = 15
    form_k: float = 5.0
    side_hl_days: float = 60.0
    side_k_team: float = 100.0  # pseudo-rounds shrinking team side rate toward the global side rate
    side_k_map: float = 80.0  # pseudo-rounds shrinking team-map side rate toward the team's overall side rate
    resid_n: int = 5
    resid_decay: float = 0.8
    lag_n: int = 10
    recency_hl_days: float = 45.0


def day_of(x) -> int:
    return pd.Timestamp(x).date().toordinal()


def recency_weight(date, ref, half_life: float = 45.0):
    """Training weight 0.5**(age/half_life); date/ref datetimes (or Series)."""
    age = (pd.to_datetime(ref, utc=True) - pd.to_datetime(date, utc=True)) / pd.Timedelta(days=1)
    return 0.5 ** (np.maximum(age, 0) / half_life)


def _exp(r1: float, r2: float, scale: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-(r1 - r2) / scale))


def _opp(s: str) -> str:
    return "t" if s == "ct" else "ct"


def _lookup(days: list, vals: list, d: int, default):
    i = bisect.bisect_left(days, d) - 1
    return vals[i] if i >= 0 else default


class History:
    """Point-in-time store built from maps / player stats / warm-up results."""

    def __init__(self, maps: pd.DataFrame, players: pd.DataFrame, matches: pd.DataFrame,
                 warmup: pd.DataFrame | None = None, params: FeatureParams = FeatureParams()):
        self.p = params
        self.maps = maps.sort_values(["date", "match_id", "map_number"]).reset_index(drop=True)
        self.matches = matches
        self.warmup = warmup
        self._build_players(players)
        self._elo_pass()

    # ------------------------------------------------------------------ players
    def _build_players(self, players: pd.DataFrame) -> None:
        mp = self.maps[["map_id", "date"]].copy()
        mp["day"] = mp["date"].map(day_of)
        d = players.merge(mp[["map_id", "day"]], on="map_id", how="inner").sort_values(["day", "map_id"])
        self.pdays: dict[int, list] = {}
        self.prat: dict[int, list] = {}
        self.pkast: dict[int, list] = {}
        for pid, day, r, k in zip(d["player_id"], d["day"], d["rating"], d["kast"]):
            self.pdays.setdefault(pid, []).append(day)
            self.prat.setdefault(pid, []).append(float(r))
            self.pkast.setdefault(pid, []).append(float(k))
        self.gdays = d["day"].tolist()
        self.gcr = np.concatenate([[0.0], np.cumsum(d["rating"].to_numpy(float))])
        self.gck = np.concatenate([[0.0], np.cumsum(d["kast"].to_numpy(float))])
        self.lineup: dict[tuple, tuple] = {}
        for (mid, tid), g in players.groupby(["map_id", "team_id"]):
            self.lineup[(mid, tid)] = tuple(sorted(g["player_id"]))

    # ------------------------------------------------------------------ Elo pass + team logs
    def _elo_pass(self) -> None:
        p = self.p
        events = []
        if self.warmup is not None and len(self.warmup):
            n2id = {}
            for a, b, c, d_ in zip(self.matches.team1_name, self.matches.team1_id, self.matches.team2_name, self.matches.team2_id):
                n2id[a] = b
                n2id[c] = d_
            for r in self.warmup.itertuples():
                t1, t2 = n2id.get(r.team1), n2id.get(r.team2)
                if t1 is None or t2 is None or r.score1 is None or r.score2 is None:
                    continue
                if str(r.format) in ("bo3", "bo5"):
                    n = int(r.score1 + r.score2)
                    share = r.score1 / max(n, 1)
                else:  # bo1 / single map: score is rounds
                    n, share = 1, float(r.score1 > r.score2)
                events.append((0, day_of(r.date), pd.Timestamp(r.date), 0, 0, "w", t1, t2, share, n))
        for r in self.maps.itertuples():
            events.append((1, day_of(r.date), r.date, r.match_id, r.map_number, "m", r))
        events.sort(key=lambda e: (e[1], e[2], e[3], e[4]))
        self.ov: dict[int, float] = {}
        self.edays: dict[int, list] = {}
        self.evals: dict[int, list] = {}
        self.mr: dict[tuple, float] = {}
        self.mdays: dict[tuple, list] = {}
        self.mvals: dict[tuple, list] = {}
        self.log: dict[int, list] = {}      # team -> list of per-map records (day-sorted)
        self.logdays: dict[int, list] = {}
        self.ctsum_days: list = []          # global side-rate prefix sums
        ctw, ctn = [0.0], [0.0]
        self.pred_log: list[dict] = []      # (map_id, team, e_map) for diagnostics / baselines
        ov, mr = self.ov, self.mr
        for ev in events:
            day = ev[1]
            if ev[5] == "w":
                _, _, _, _, _, _, t1, t2, share, n = ev
                a, b = ov.setdefault(t1, p.elo_init), ov.setdefault(t2, p.elo_init)
                e = _exp(a, b, p.elo_scale)
                k = p.elo_k * math.sqrt(n) * p.warm_k_mult
                ov[t1], ov[t2] = a + k * (share - e), b - k * (share - e)
                for t in (t1, t2):
                    self.edays.setdefault(t, []).append(day)
                    self.evals.setdefault(t, []).append(ov[t])
                continue
            r = ev[6]
            t1, t2, m = r.team1_id, r.team2_id, r.map_name
            a, b = ov.setdefault(t1, p.elo_init), ov.setdefault(t2, p.elo_init)
            ma, mb = mr.setdefault((t1, m), a), mr.setdefault((t2, m), b)
            e_ov = _exp(a, b, p.elo_scale)
            e_m = _exp(ma, mb, p.elo_scale)
            res = 1.0 if r.team1_score > r.team2_score else 0.0
            ov[t1], ov[t2] = a + p.elo_k * (res - e_ov), b - p.elo_k * (res - e_ov)
            mr[(t1, m)], mr[(t2, m)] = ma + p.elo_k_map * (res - e_m), mb - p.elo_k_map * (res - e_m)
            for t in (t1, t2):
                self.edays.setdefault(t, []).append(day)
                self.evals.setdefault(t, []).append(ov[t])
                self.mdays.setdefault((t, m), []).append(day)
                self.mvals.setdefault((t, m), []).append(mr[(t, m)])
            self.pred_log.append(dict(map_id=r.map_id, e_map=e_m, e_overall=e_ov))
            # per-team log record (actual vs Elo expectation valid just before this map)
            tot1 = r.team1_score + r.team2_score
            ct_n_tot = None
            if not pd.isna(getattr(r, "team1_ct_rounds", np.nan)):
                c1c, c1t, c2c, c2t = r.team1_ct_rounds, r.team1_t_rounds, r.team2_ct_rounds, r.team2_t_rounds
                ct_n_tot = c1c + c1t + c2c + c2t
                ctw.append(ctw[-1] + c1c + c2c)
                ctn.append(ctn[-1] + ct_n_tot)
            else:
                c1c = c1t = c2c = c2t = None
                ctw.append(ctw[-1])
                ctn.append(ctn[-1])
            self.ctsum_days.append(day)
            for t, o, e, share_a, won, mine, theirs, side_stats in (
                (t1, t2, e_m, r.team1_score / tot1, res, r.team1_score, r.team2_score,
                 None if c1c is None else dict(ct_w=c1c, ct_n=c1c + c2t, t_w=c1t, t_n=c1t + c2c)),
                (t2, t1, 1 - e_m, r.team2_score / tot1, 1 - res, r.team2_score, r.team1_score,
                 None if c1c is None else dict(ct_w=c2c, ct_n=c2c + c1t, t_w=c2t, t_n=c2t + c1c)),
            ):
                rec = dict(day=day, map=m, map_id=r.map_id, won=won, share=share_a, e_map=e,
                           e_share=0.5 + SHARE_SLOPE * (e - 0.5), rd=mine - theirs,
                           lineup=self.lineup.get((r.map_id, t), ()), **(side_stats or {}))
                self.log.setdefault(t, []).append(rec)
                self.logdays.setdefault(t, []).append(day)
        self.ctw, self.ctn = np.array(ctw), np.array(ctn)

    # ------------------------------------------------------------------ point-in-time queries
    def _gbar_ct(self, d: int) -> float:
        i = bisect.bisect_left(self.ctsum_days, d)
        return float((self.ctw[i] + 0.5 * 200) / (self.ctn[i] + 200))

    def _pop_mean(self, d: int):
        i = bisect.bisect_left(self.gdays, d)
        if i == 0:
            return 1.0, 0.72
        return self.gcr[i] / i, self.gck[i] / i

    def elo(self, team: int, map_name: str, d: int) -> tuple[float, float, int]:
        ov = _lookup(self.edays.get(team, []), self.evals.get(team, []), d, self.p.elo_init)
        md, mv = self.mdays.get((team, map_name), []), self.mvals.get((team, map_name), [])
        n = bisect.bisect_left(md, d)
        return ov, (mv[n - 1] if n else ov), n

    def form(self, team: int, d: int) -> tuple[float, float, int]:
        p = self.p
        mu_r, mu_k = self._pop_mean(d)
        ld = self.logdays.get(team, [])
        i = bisect.bisect_left(ld, d)
        if i == 0:
            return mu_r, mu_k, 0
        lineup = self.log[team][i - 1]["lineup"]
        rs, ks, n_tot = [], [], 0
        for pid in lineup:
            days = self.pdays.get(pid, [])
            j = bisect.bisect_left(days, d)
            lo = max(0, j - p.form_n)
            r_, k_ = self.prat[pid][lo:j], self.pkast[pid][lo:j]
            n = len(r_)
            n_tot += n
            rs.append((sum(r_) + p.form_k * mu_r) / (n + p.form_k))
            ks.append((sum(k_) + p.form_k * mu_k) / (n + p.form_k))
        if not rs:
            return mu_r, mu_k, 0
        return float(np.mean(rs)), float(np.mean(ks)), n_tot

    def sides(self, team: int, map_name: str, d: int) -> dict:
        p = self.p
        g_ct = self._gbar_ct(d)
        ld = self.logdays.get(team, [])
        i = bisect.bisect_left(ld, d)
        recs = [r for r in self.log.get(team, [])[:i] if "ct_w" in r]
        out = {}
        for side, g in (("ct", g_ct), ("t", 1 - g_ct)):
            w_all = w_map = x_all = x_map = 0.0
            for r in recs:
                w = 0.5 ** ((d - r["day"]) / p.side_hl_days)
                n_, x_ = r[f"{side}_n"], r[f"{side}_w"]
                w_all += w * n_
                x_all += w * x_
                if r["map"] == map_name:
                    w_map += w * n_
                    x_map += w * x_
            r_team = (x_all + p.side_k_team * g) / (w_all + p.side_k_team)
            r_map = (x_map + p.side_k_map * r_team) / (w_map + p.side_k_map)
            out[f"{side}_rate"] = r_map
            out[f"{side}_n"] = w_map
        out["gbar_ct"] = g_ct
        return out

    def lagged(self, team: int, d: int) -> dict:
        p = self.p
        ld = self.logdays.get(team, [])
        i = bisect.bisect_left(ld, d)
        recs = self.log.get(team, [])[max(0, i - max(p.resid_n, p.lag_n)):i][::-1]  # most recent first
        r5 = recs[: p.resid_n]
        w = np.array([p.resid_decay ** k for k in range(len(r5))])
        if len(r5):
            rs = float(np.sum(w * np.array([r["share"] - r["e_share"] for r in r5])) / (w.sum() + 1.0))
            rm = float(np.sum(w * np.array([r["won"] - r["e_map"] for r in r5])) / (w.sum() + 1.0))
        else:
            rs = rm = 0.0
        rN = recs[: p.lag_n]
        n = len(rN)
        wr = (sum(r["won"] for r in rN) + 0.5 * 5) / (n + 5) - 0.5
        rd = sum(r["rd"] for r in rN) / (n + 3) / 10.0  # round diff per map, /10 -> ~unit scale
        return dict(resid_share=rs, resid_map=rm, lag_winrate=wr, lag_rd=rd, n_lag=n)

    def features(self, team: int, map_name: str, asof) -> dict:
        """All features for ``team`` on ``map_name`` using only data from calendar days strictly before ``asof``."""
        d = asof if isinstance(asof, (int, np.integer)) else day_of(asof)
        ov, em, n = self.elo(team, map_name, d)
        rf, kf, npl = self.form(team, d)
        f = dict(elo_overall=ov, elo_map=em, elo_map_n=n, rating_form=rf, kast_form=kf, n_player_maps=npl)
        f.update(self.sides(team, map_name, d))
        f.update(self.lagged(team, d))
        return f


def load_inputs(root: Path = PROC):
    import polars as pl
    maps = pl.read_parquet(root / "maps.parquet").to_pandas()
    players = pl.read_parquet(root / "player_map_stats.parquet").to_pandas()
    matches = pl.read_parquet(root / "matches.parquet").to_pandas()
    warm = INTERIM / "hltv" / "warmup_results.parquet"
    warmup = pd.read_parquet(warm) if warm.exists() else None
    if warmup is not None:  # series-level warm-up only for days with no map-level data (never double count)
        first = pd.Timestamp(maps["date"].min()).tz_convert("UTC").normalize()
        warmup = warmup[pd.to_datetime(warmup["date"], utc=True) < first]
        warmup = warmup if len(warmup) else None
    return maps, players, matches, warmup


def build_history(params: FeatureParams = FeatureParams(), inputs=None) -> History:
    maps, players, matches, warmup = inputs or load_inputs()
    return History(maps, players, matches, warmup, params)


def feature_table(h: History, maps: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (map, team): the features each team had before the match containing that map."""
    maps = h.maps if maps is None else maps
    rows = []
    for r in maps.itertuples():
        d = day_of(r.date)
        for tid, oid in ((r.team1_id, r.team2_id), (r.team2_id, r.team1_id)):
            f = h.features(tid, r.map_name, d)
            rows.append(dict(match_id=r.match_id, map_id=r.map_id, map_number=r.map_number, date=r.date,
                             team_id=tid, opp_id=oid, map_name=r.map_name, is_team1=bool(tid == r.team1_id), **f))
    df = pd.DataFrame(rows)
    ref = df["date"].max()
    df["recency_w"] = recency_weight(df["date"], ref, h.p.recency_hl_days)
    return df


def tune_elo(inputs=None, cutoff="2026-11-01", ks=(8, 16, 24, 32, 48), kms=(8, 16, 32)) -> tuple[FeatureParams, pd.DataFrame]:
    """Pick (K, K_map) minimising sequential map-level Elo log-loss on maps before ``cutoff`` (after 2 weeks burn-in)."""
    inputs = inputs or load_inputs()
    maps, players, matches, warmup = inputs
    cut = pd.Timestamp(cutoff, tz="UTC")
    early = maps[maps["date"] < cut]
    res = []
    for k in ks:
        for km in kms:
            h = History(early, players, matches, warmup, FeatureParams(elo_k=k, elo_k_map=km))
            pl_ = pd.DataFrame(h.pred_log).merge(h.maps[["map_id", "date", "team1_score", "team2_score"]], on="map_id")
            pl_ = pl_[pl_["date"] >= early["date"].min() + pd.Timedelta(days=14)]
            y = (pl_.team1_score > pl_.team2_score).to_numpy(float)
            for col in ("e_map", "e_overall"):
                p_ = np.clip(pl_[col].to_numpy(), 1e-4, 1 - 1e-4)
                res.append(dict(k=k, k_map=km, which=col, logloss=float(-np.mean(y * np.log(p_) + (1 - y) * np.log(1 - p_))), n=len(y)))
    r = pd.DataFrame(res)
    best = r[r.which == "e_map"].sort_values("logloss").iloc[0]
    return FeatureParams(elo_k=float(best.k), elo_k_map=float(best.k_map)), r
