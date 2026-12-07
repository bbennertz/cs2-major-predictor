"""v2 refit on 2026-06-01..2026-12-07 map-level data, with recency half-life / feature-set grid, map calibration slope
and previous-map momentum.  Writes ONLY to data/interim/model/v2/ and data/reports/model/backtest_v2.md.

    PYTHONPATH=src python -m cs2pred.model.backtest_v2
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from cs2pred.economy.transitions import load_transitions

from .backtest import elo_scale_fit, metrics, series_probs
from .features import MAJOR_EVENT_IDS, PROC, build_history, feature_table, load_inputs, tune_elo
from .round_model import (ECON_DIR, MODEL_DIR, fit_econ, fit_round_model, g_grid, load_econ_pairs, logit, save_model,
                          sigmoid)

log = logging.getLogger("model.backtest_v2")
V2 = MODEL_DIR / "v2"
REPORT = PROC.parents[1] / "data" / "reports" / "model"
V1 = dict(major_map=dict(logloss=0.6884, brier=0.2472, acc=0.5798), major_series=0.6763, pre_nov=0.6758)
HLS = (45, 60, 90)
DROPS = {"full": (), "-kast": ("kast",), "-side": ("side",), "-kast-side": ("kast", "side")}
MOMS = (0.0, 0.1, 0.2)


def fit_slope(y, p) -> float:
    z, y = logit(np.asarray(p, float)), np.asarray(y, float)

    def nll(a):
        q = np.clip(sigmoid(a * z), 1e-6, 1 - 1e-6)
        return -np.sum(y * np.log(q) + (1 - y) * np.log(1 - q))

    return float(minimize_scalar(nll, bounds=(0.05, 2.0), method="bounded").x)


def cal(p, a):
    return sigmoid(a * logit(np.asarray(p, float)))


class Ctx:
    def __init__(self):
        self.inputs = load_inputs()
        maps0, self.players, self.matches, self.warmup = self.inputs
        self.vetoes = pd.read_parquet(PROC / "vetoes.parquet")
        self.params, self.tune = tune_elo(self.inputs)
        self.h = build_history(self.params, self.inputs)
        self.ft = feature_table(self.h)
        self.feats = {(r["map_id"], r["team_id"]): r for r in self.ft.to_dict("records")}
        self.maps = self.h.maps.merge(self.matches[["match_id", "event_id", "stage", "best_of"]], on="match_id", how="left")
        self.maj = self.maps.event_id.isin(MAJOR_EVENT_IDS)
        self.econ = fit_econ(load_econ_pairs(), K=4)
        self.T, _ = load_transitions(ECON_DIR / "transitions_pooled.npz")
        self.g = g_grid(self.econ, self.T)

    def fit(self, tr, hl, drop, ref=None):
        return fit_round_model(tr, self.feats, None, hist=self.h, ref=ref if ref is not None else tr.date.max(),
                               econ=self.econ, T=self.T, g=self.g, hl=hl, drop=list(drop))

    def pred(self, m, te):
        return np.array([m.p_map_from_feats(self.feats[(r.map_id, r.team1_id)], self.feats[(r.map_id, r.team2_id)], r.map_name)
                         for r in te.itertuples()])

    def oos(self, window, hl, drop, start="2026-08-01") -> pd.DataFrame:
        """Walk-forward OOS raw map predictions inside ``window``: monthly expanding refits from ``start``."""
        bounds = list(pd.date_range(start, window.date.max() + pd.Timedelta(days=1), freq="MS", tz="UTC"))
        bounds.append(window.date.max() + pd.Timedelta(days=1))
        out = []
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            tr, te = window[window.date < lo], window[(window.date >= lo) & (window.date < hi)]
            if len(te) == 0 or len(tr) < 150:
                continue
            m = self.fit(tr, hl, drop)
            d = te[["map_id", "match_id", "date", "map_number", "map_name", "team1_id", "team2_id", "team1_score", "team2_score"]].copy()
            d["p_raw"], d["fold"] = self.pred(m, te), lo
            out.append(d)
        r = pd.concat(out)
        r["y"] = (r.team1_score > r.team2_score).astype(float)
        return r


def y_of(df):
    return (df.team1_score > df.team2_score).to_numpy(float)


def run(write: bool = True) -> dict:
    t0 = time.time()
    c = Ctx()
    maps = c.maps
    major_start = maps.loc[c.maj, "date"].min()
    pre = maps[~c.maj & (maps.date < major_start)]
    major = maps[c.maj].sort_values(["date", "match_id", "map_number"])
    cut = pd.Timestamp("2026-11-01", tz="UTC")
    checks = {"major": (pre, major), "pre_nov": (pre[pre.date < cut], pre[pre.date >= cut])}
    log.info("maps total %d pre %d major %d; elo %s (%.0fs)", len(maps), len(pre), len(major), c.params, time.time() - t0)

    def elo_d(df):
        return np.array([c.feats[(r.map_id, r.team1_id)]["elo_map"] - c.feats[(r.map_id, r.team2_id)]["elo_map"] for r in df.itertuples()])

    grid = {}  # (hl, dropname, check) -> dict(raw, a, p_raw, beta)
    elo = {}
    for ck, (tr, te) in checks.items():
        s = elo_scale_fit(elo_d(tr), y_of(tr))
        elo[ck] = dict(metrics(y_of(te), 1 / (1 + 10 ** (-s * elo_d(te) / 400))), scale=s)
    for hl in HLS:
        for dn, drop in DROPS.items():
            for ck, (tr, te) in checks.items():
                m = c.fit(tr, hl, drop)
                p = c.pred(m, te)
                o = c.oos(tr, hl, drop)
                a = fit_slope(o.y, o.p_raw)
                grid[(hl, dn, ck)] = dict(p=p, a=a, beta={k: float(b) for k, b in zip(m.cols, m.beta) if not k.startswith("m_")},
                                          raw=metrics(y_of(te), p), cal=metrics(y_of(te), cal(p, a)), n_oos=len(o))
                log.info("hl=%s %s %s a=%.2f raw=%.4f cal=%.4f (%.0fs)", hl, dn, ck, a, grid[(hl, dn, ck)]["raw"]["logloss"],
                         grid[(hl, dn, ck)]["cal"]["logloss"], time.time() - t0)

    def avg(hl, dn, key):
        return np.mean([grid[(hl, dn, ck)][key]["logloss"] for ck in checks])

    # selection: half-life by average raw log-loss over both checks (full columns); then simplest column set not worse
    best_hl = min(HLS, key=lambda h: avg(h, "full", "raw"))
    order = ["-kast-side", "-kast", "-side", "full"]  # simplest first
    chosen_dn = "full"
    for dn in order:
        if avg(best_hl, dn, "raw") <= avg(best_hl, "full", "raw") + 1e-9:
            chosen_dn = dn
            break
    hl, dn = best_hl, chosen_dn
    drop = DROPS[dn]
    use_cal = all(grid[(hl, dn, ck)]["cal"]["logloss"] <= grid[(hl, dn, ck)]["raw"]["logloss"] for ck in checks)
    log.info("chosen hl=%s cols=%s calibration kept=%s", hl, dn, use_cal)

    # ---- series with / without calibration and momentum (chosen config)
    mt = c.matches[c.matches.event_id.isin(MAJOR_EVENT_IDS)]
    ser = {}
    for ck, (tr, te) in checks.items():
        g_ = grid[(hl, dn, ck)]
        for tag, pp in (("raw", g_["p"]), ("cal", cal(g_["p"], g_["a"]))):
            pm = {(r.match_id, r.map_name): p for r, p in zip(te.itertuples(), pp)}
            for mm in MOMS:
                s = series_probs(te, c.matches if ck == "major" else c.matches, c.vetoes, pm, mm)
                ser[(ck, tag, mm)] = metrics(s.y, s.p_team1)
    # Elo-only series on Major
    # walk-forward Bo3 series on pre-Major (monthly refits from Aug 1, calibration slope fitted on earlier folds only)
    o = c.oos(pre, hl, drop)
    folds = sorted(o.fold.unique())
    o["p_cal"] = o.p_raw
    for i, f in enumerate(folds):
        prev = o[o.fold < f]
        a_i = fit_slope(prev.y, prev.p_raw) if len(prev) >= 100 else 1.0
        o.loc[o.fold == f, "p_cal"] = cal(o.loc[o.fold == f, "p_raw"], a_i)
    bo3 = c.matches[(c.matches.best_of == 3) & ~c.matches.event_id.isin(MAJOR_EVENT_IDS)]
    wf = {}
    for tag, col in (("raw", "p_raw"), ("cal", "p_cal")):
        pm = {(r.match_id, r.map_name): getattr(r, col) for r in o.itertuples()}
        for mm in MOMS:
            s = series_probs(o, bo3, c.vetoes, pm, mm)
            wf[(tag, mm)] = dict(metrics(s.y, s.p_team1))
    wf_map = {tag: metrics(o.y, o[col]) for tag, col in (("raw", "p_raw"), ("cal", "p_cal"))}
    # momentum choice: m=0.1 kept only if it improves series LL vs 0 in BOTH (Major, walk-forward), calibrated or raw per use_cal
    tag = "cal" if use_cal else "raw"
    m_ok = {mm: (ser[("major", tag, mm)]["logloss"] < ser[("major", tag, 0.0)]["logloss"]
                 and wf[(tag, mm)]["logloss"] < wf[(tag, 0.0)]["logloss"]) for mm in MOMS if mm}
    mom = 0.1 if m_ok[0.1] else 0.0
    log.info("momentum ok %s -> %s", m_ok, mom)

    # ---- final fit on all data to the last map
    final = c.fit(maps, hl, drop, ref=maps.date.max())
    of = c.oos(maps, hl, drop)
    a_final = fit_slope(of.y, of.p_raw) if use_cal else 1.0
    final.cal_slope = a_final
    final.meta = dict(variant="base", version="v2", elo_params=c.params.__dict__, asof="2026-12-07", n_maps=len(maps),
                      window="2026-06-01..2026-12-07", recency_half_life_days=hl, columns=dn, calibration_kept=use_cal,
                      calibration_slope_oos_all=float(fit_slope(of.y, of.p_raw)), series_momentum_logit=mom)
    V2.mkdir(parents=True, exist_ok=True)
    save_model(final, V2)
    js = json.loads((V2 / "round_model.json").read_text(encoding="utf-8"))
    js["series_momentum_logit"] = mom
    js["map_calibration_slope"] = float(a_final)
    (V2 / "round_model.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    c.ft.to_parquet(V2 / "features_team_map.parquet", index=False)
    c.tune.to_csv(V2 / "elo_tuning.csv", index=False)
    res = dict(elo=elo, grid={f"{k[0]}|{k[1]}|{k[2]}": {kk: vv for kk, vv in v.items() if kk != "p"} for k, v in grid.items()},
               ser={f"{k[0]}|{k[1]}|{k[2]}": v for k, v in ser.items()}, wf={f"{k[0]}|{k[1]}": v for k, v in wf.items()},
               wf_map=wf_map, chosen=dict(hl=hl, cols=dn, cal=use_cal, a_final=a_final, mom=mom, m_ok={str(k): v for k, v in m_ok.items()}),
               n=dict(maps=len(maps), pre=len(pre), major=len(major), wf_series=int(wf[("raw", 0.0)]["n"])))
    (V2 / "backtest_v2_results.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    write_report(res)
    log.info("done %.0fs", time.time() - t0)
    return res


def write_report(r):
    f = lambda d: f"{d['logloss']:.4f} | {d['brier']:.4f} | {d['acc']:.3f}"
    ch = r["chosen"]
    L = ["# Round-win model backtest v2 (6-month window 2026-06-01..2026-12-07)", "",
         f"Generated by `python -m cs2pred.model.backtest_v2`. Maps: {r['n']['maps']} total, {r['n']['pre']} pre-Major, {r['n']['major']} Major. "
         "Features strictly pre-match; series-level warm-up dropped (map-level data covers the whole window).", "",
         f"**Chosen**: half-life {ch['hl']} d, columns `{ch['cols']}`, calibration kept={ch['cal']} (slope a={ch['a_final']:.3f}), series momentum m={ch['mom']}.", "",
         "v1 reference (backtest.md): Major maps LL 0.6884 / Brier 0.2472 / acc 0.580; Major series LL 0.6763; pre-Nov maps LL 0.6758.", "",
         "## Elo-only baseline", "", "| check | n | LL | Brier | acc | scale |", "|---|---|---|---|---|---|"]
    for ck, d in r["elo"].items():
        L.append(f"| {ck} | {d['n']} | {f(d)} | {d['scale']:.2f} |")
    L += ["", "## Map-level grid (raw = uncalibrated; cal = slope fitted on walk-forward OOS maps inside the training window)", "",
          "| half-life | columns | check | n | raw LL | raw Brier | raw acc | a | cal LL | cal Brier | cal acc |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for k, v in r["grid"].items():
        hl, dn, ck = k.split("|")
        L.append(f"| {hl} | {dn} | {ck} | {v['raw']['n']} | {f(v['raw'])} | {v['a']:.3f} | {f(v['cal'])} |")
    L += ["", "## Series-level (chosen config)", "", "Major: played order, 99 series. m = previous-map momentum logit.", "",
          "| check | calibration | m | n | LL | Brier | acc |", "|---|---|---|---|---|---|---|"]
    for k, v in r["ser"].items():
        ck, tag, mm = k.split("|")
        L.append(f"| {ck} | {tag} | {mm} | {v['n']} | {f(v)} |")
    L += ["", f"Pre-Major walk-forward Bo3 series (monthly refits from 2026-08-01, calibration slope from earlier folds only; "
          f"{r['n']['wf_series']} series):", "", "| calibration | m | n | LL | Brier | acc |", "|---|---|---|---|---|---|"]
    for k, v in r["wf"].items():
        tag, mm = k.split("|")
        L.append(f"| {tag} | {mm} | {v['n']} | {f(v)} |")
    L += ["", "Walk-forward map-level: " + "; ".join(f"{t} LL {v['logloss']:.4f} (n={v['n']})" for t, v in r["wf_map"].items()),
          "", f"Momentum kept only if series LL improves in both the Major and the walk-forward sets: {ch['m_ok']} -> m={ch['mom']}.", ""]
    L += ["## Coefficients (standardised features), by config", "", "| half-life | columns | check | " + " | ".join(["elo_ov", "elo_dev", "rating", "kast", "side", "ct_sign"]) + " |", "|---|---|---|---|---|---|---|---|---|"]
    for k, v in r["grid"].items():
        hl, dn, ck = k.split("|")
        L.append(f"| {hl} | {dn} | {ck} | " + " | ".join(f"{v['beta'][c]:+.3f}" if c in v["beta"] else "-" for c in ["elo_ov", "elo_dev", "rating", "kast", "side", "ct_sign"]) + " |")
    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "backtest_v2.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run()
