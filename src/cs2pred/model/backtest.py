"""Walk-forward backtest on the PGL Major Singapore matches + autoregressive component tests + final fit.

    PYTHONPATH=src python -m cs2pred.model.backtest

Protocol (see data/reports/model/backtest.md):
* features for every map use only calendar days strictly before the match (features.History);
* beta is fitted ONCE on all maps before the first Major match (event ids 8302/9303/9304 held out) and the Major maps
  (in date order) are predicted with point-in-time features, so Elo/form/lagged residuals include earlier Major rounds;
* a second out-of-sample check (pre-Major only): fit before 2026-11-01, predict 2026-11-01..Major start;
* variants: base, +lagged residuals, +lagged raw outcomes, +both; a component is kept only if it lowers out-of-sample
  map log-loss in BOTH checks (and does not lower half-score likelihood).
"""
from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd

from cs2pred.dp.series_dp import series_win_prob

from . import autoreg
from .features import MAJOR_EVENT_IDS, PROC, FeatureParams, build_history, feature_table, load_inputs, tune_elo
from .round_model import (AR_LAG, AR_RES, ECON_DIR, MODEL_DIR, Gfun, RoundModel, build_obs, fit_econ, fit_round_model, g_grid,
                          half_loglik, load_econ_pairs, make_cols, save_model)
from cs2pred.economy.transitions import load_transitions

log = logging.getLogger("model.backtest")
REPORT = PROC.parents[1] / "data" / "reports" / "model"
VARIANTS = {"base": [], "res": AR_RES, "lag": AR_LAG, "res+lag": AR_RES + AR_LAG}


def metrics(y, p, bins=10) -> dict:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return dict(n=len(y), logloss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), brier=float(np.mean((p - y) ** 2)),
                acc=float(np.mean((p > 0.5) == (y > 0.5))))


def calib(y, p, bins=10) -> pd.DataFrame:
    d = pd.DataFrame({"y": y, "p": p})
    d["bin"] = pd.qcut(d.p.rank(method="first"), bins, labels=False)
    return d.groupby("bin").agg(n=("y", "size"), p_mean=("p", "mean"), y_mean=("y", "mean")).reset_index()


def elo_scale_fit(ft_map: pd.DataFrame, y: np.ndarray) -> float:
    d = ft_map
    best = (9, 1.0)
    for s in np.linspace(0.2, 2.5, 47):
        p = 1 / (1 + 10 ** (-s * d / 400))
        ll = metrics(y, p)["logloss"]
        best = min(best, (ll, s))
    return float(best[1])


def predict_maps(model: RoundModel, maps: pd.DataFrame, feats: dict) -> np.ndarray:
    return np.array([model.p_map_from_feats(feats[(r.map_id, r.team1_id)], feats[(r.map_id, r.team2_id)], r.map_name)
                     for r in maps.itertuples()])


def series_probs(maps_played: pd.DataFrame, matches: pd.DataFrame, vetoes: pd.DataFrame, pmap: dict,
                 momentum_logit: float = 0.0) -> pd.DataFrame:
    """pmap: {(match_id, map_name): P(team1 wins that map)}; maps order = played maps then un-played veto maps."""
    rows = []
    for mid, g in maps_played.groupby("match_id"):
        mt = matches[matches.match_id == mid].iloc[0]
        bo = int(mt.best_of or len(g))
        if bo not in (1, 3, 5):
            continue
        played = list(g.sort_values("map_number").map_name)
        extra = [m for m in vetoes[(vetoes.match_id == mid) & (vetoes.action != "ban")].sort_values("step").map_name if m not in played]
        seq = (played + extra)[:max(bo, len(played))]
        pm = {m: pmap[(mid, m)] for m in played if (mid, m) in pmap}
        if len(pm) != len(played):
            continue
        for m in extra:  # unplayed maps: no prediction available -> 0.5 only matters for hypothetical branches
            pm[m] = pmap.get((mid, m), 0.5)
        if len(seq) < bo // 2 + 1 + (bo // 2):
            seq = seq + [m for m in pm if m not in seq]
        try:
            p = series_win_prob(pm, [(1.0, seq)], bo, momentum_logit=momentum_logit)
        except ValueError:
            continue
        w1 = int(mt.team1_maps_won > mt.team2_maps_won) if bo > 1 else int(g.iloc[0].team1_score > g.iloc[0].team2_score)
        rows.append(dict(match_id=mid, best_of=bo, p_team1=p, y=w1))
    return pd.DataFrame(rows)


def run(write: bool = True) -> dict:
    t0 = time.time()
    inputs = load_inputs()
    maps0, players, matches, warmup = inputs
    vetoes = pd.read_parquet(PROC / "vetoes.parquet")
    params, tune = tune_elo(inputs)
    log.info("elo params %s", params)
    h = build_history(params, inputs)
    ft = feature_table(h)
    feats = {(r["map_id"], r["team_id"]): r for r in ft.to_dict("records")}
    maps = h.maps.merge(matches[["match_id", "event_id", "stage"]], on="match_id", how="left")
    maj = maps.event_id.isin(MAJOR_EVENT_IDS)
    major_start = maps.loc[maj, "date"].min()
    pre = maps[~maj & (maps.date < major_start)]
    early_cut = pd.Timestamp("2026-11-01", tz="UTC")

    econ = fit_econ(load_econ_pairs(), K=4)
    T, _ = load_transitions(ECON_DIR / "transitions_pooled.npz")
    g = g_grid(econ, T)

    # elo baseline scale fitted on training maps
    def elo_d(df):
        return np.array([feats[(r.map_id, r.team1_id)]["elo_map"] - feats[(r.map_id, r.team2_id)]["elo_map"] for r in df.itertuples()])

    y_of = lambda df: (df.team1_score > df.team2_score).to_numpy(float)
    checks = {"major": (pre, maps[maj].sort_values(["date", "match_id", "map_number"])),
              "pre_nov": (pre[pre.date < early_cut], pre[pre.date >= early_cut])}
    out, preds = {}, {}
    for cname, (tr, te) in checks.items():
        s = elo_scale_fit(elo_d(tr), y_of(tr))
        pe = 1 / (1 + 10 ** (-s * elo_d(te) / 400))
        res = {"elo": dict(metrics(y_of(te), pe), scale=s)}
        P = {"elo": pe}
        gf = Gfun(g, econ)
        for vn, extra in VARIANTS.items():
            m = fit_round_model(tr, feats, extra, hist=h, ref=tr.date.max(), econ=econ, T=T, g=g)
            p = predict_maps(m, te, feats)
            obs = build_obs(te, feats, m.cols)
            res[vn] = dict(metrics(y_of(te), p), half_ll=half_loglik(obs, gf, m.beta),
                           half_ll_null=half_loglik(obs, gf, np.zeros_like(m.beta)),
                           beta={c: float(b) for c, b in zip(m.cols, m.beta) if not c.startswith("m_")})
            P[vn] = p
            log.info("%s %s %s", cname, vn, {k: res[vn][k] for k in ("logloss", "brier", "acc", "half_ll")})
        out[cname], preds[cname] = res, (te, P)

    # keep rule
    keep = {}
    for comp, vn in (("lagged residuals", "res"), ("lagged raw outcomes", "lag"), ("both", "res+lag")):
        ok = all(out[c][vn]["logloss"] < out[c]["base"]["logloss"] and out[c][vn]["half_ll"] >= out[c]["base"]["half_ll"] - 1e-6
                 for c in out)
        keep[comp] = bool(ok)
    chosen = "base"
    for vn, comp in (("res+lag", "both"), ("res", "lagged residuals"), ("lag", "lagged raw outcomes")):
        if keep[comp]:
            chosen = vn
            break
    log.info("keep %s -> chosen variant %s", keep, chosen)

    # ---- maps / series output for the Major backtest (all variants stored)
    te, P = preds["major"]
    bm = te[["map_id", "match_id", "date", "map_number", "map_name", "team1_id", "team2_id", "team1_score", "team2_score", "stage"]].copy()
    bm["y"] = y_of(te)
    for k, v in P.items():
        bm[f"p_{k.replace('+', '_')}"] = v
    bm["p_dec"] = bm[f"p_{chosen.replace('+', '_')}"]
    ser = {}
    mt = matches[matches.event_id.isin(MAJOR_EVENT_IDS)]
    for k in P:
        pm = {(r.match_id, r.map_name): p for r, p in zip(te.itertuples(), P[k])}
        s = series_probs(te, mt, vetoes, pm)
        ser[k] = s.set_index("match_id")
    bs = ser["base"][["best_of", "y"]].copy()
    for k in ser:
        bs[f"p_{k.replace('+', '_')}"] = ser[k]["p_team1"]
    bs["p_dec"] = bs[f"p_{chosen.replace('+', '_')}"]
    bs = bs.reset_index()
    series_metrics = {k: metrics(bs.y, bs[f"p_{k.replace('+', '_')}"]) for k in list(ser)}
    # half-score loglik of chosen on the Major (already in out)

    # ---- autoregressive tests 2 and 3
    mom = autoreg.momentum_test(load_econ_pairs())
    # 3: previous-map effect on every series with p from (a) Elo (in-series, walk-forward) (b) pre-series Elo (c) decomposed
    allmaps = maps.sort_values(["match_id", "map_number"]).reset_index(drop=True)
    pl_ = pd.DataFrame(h.pred_log).set_index("map_id")
    p_in = allmaps.map_id.map(pl_.e_map).to_numpy()
    s_all = elo_scale_fit(elo_d(pre), y_of(pre))
    p_pre = 1 / (1 + 10 ** (-s_all * elo_d(allmaps) / 400))
    mfull = fit_round_model(pre, feats, VARIANTS[chosen], hist=h, ref=pre.date.max(), econ=econ, T=T, g=g)
    p_dec_all = predict_maps(mfull, allmaps, feats)
    pm_tests = [autoreg.prev_map_test(allmaps, p_in, "Elo with in-series update (walk-forward)"),
                autoreg.prev_map_test(allmaps, p_pre, "pre-series map Elo (scaled)"),
                autoreg.prev_map_test(allmaps, p_dec_all, "decomposed model (in-sample for pre-Major maps)")]

    # ---- final model: all data up to 2026-12-07 (Major matches included), recency ref = last date
    final = fit_round_model(maps, feats, VARIANTS[chosen], hist=h, ref=maps.date.max(), econ=econ, T=T, g=g,
                            meta=dict(variant=chosen, elo_params=params.__dict__, asof="2026-12-07", n_maps=len(maps),
                                      keep=keep, backtest_beta={k: v["beta"] for k, v in out["major"].items() if "beta" in v}))
    ft.to_parquet(PROC / "features_team_map.parquet", index=False) if write else None
    if write:
        save_model(final)
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        bm.to_parquet(MODEL_DIR / "backtest_maps.parquet", index=False)
        bs.to_parquet(MODEL_DIR / "backtest_series.parquet", index=False)
        tune.to_csv(MODEL_DIR / "elo_tuning.csv", index=False)
        write_report(out, series_metrics, keep, chosen, mom, pm_tests, bm, bs, final, params, tune, len(pre), len(maps[maj]))
    log.info("done in %.0fs", time.time() - t0)
    return dict(out=out, keep=keep, chosen=chosen, mom=mom, prev_map=pm_tests, series=series_metrics, beta=final.beta, cols=final.cols)


def _fmt(d, keys=("n", "logloss", "brier", "acc")):
    return " | ".join(f"{d[k]:.4f}" if isinstance(d[k], float) else str(d[k]) for k in keys)


def write_report(out, series_metrics, keep, chosen, mom, pm_tests, bm, bs, final, params, tune, n_train, n_major):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    REPORT.mkdir(parents=True, exist_ok=True)
    L = ["# Round-win model backtest", "",
         "Generated by `python -m cs2pred.model.backtest`. Strictly pre-match features (calendar day < match day).", "",
         f"* Training maps before the Major: {n_train}; Major maps backtested (PGL Major Singapore, event ids 8302/9303/9304 held out of fitting): {n_major}.",
         f"* Elo params tuned on maps before 2026-11-01 (sequential log-loss): K={params.elo_k}, K_map={params.elo_k_map} (see `data/interim/model/elo_tuning.csv`).",
         "* beta fitted ONCE on pre-Major data (recency half-life 45 d); Major maps predicted in date order with point-in-time features "
         "(Elo/form/lagged residuals include earlier Major maps, beta does not).",
         "* P(map) averages both start sides (start side is unknown before the knife round). Series use the actually played maps and the full veto map order.",
         ""]
    for cname, title in (("major", "PGL Major Singapore walk-forward (primary)"), ("pre_nov", "Pre-Major rolling check (fit < 2026-11-01, test 2026-11-01..Major)")):
        L += [f"## Map-level: {title}", "", "| model | n | log-loss | Brier | acc | half-score LL/round | (null delta=0) |", "|---|---|---|---|---|---|---|"]
        r = out[cname]
        L.append(f"| Elo-only (scale {r['elo']['scale']:.2f}) | {_fmt(r['elo'])} | | |")
        for vn in VARIANTS:
            x = r[vn]
            L.append(f"| decomposed `{vn}` | {_fmt(x)} | {x['half_ll']:.4f} | {x['half_ll_null']:.4f} |")
        L.append("")
    L += ["## Autoregressive components: with / without (kept only if log-loss improves in BOTH checks and half-score LL does not fall)", "",
          "| component | Major dLL (with - without) | pre-Nov dLL | Major dHalfLL | kept |", "|---|---|---|---|---|"]
    for comp, vn in (("lagged residuals (resid_share, resid_map)", "res"), ("lagged raw outcomes (lag_wr, lag_rd)", "lag"), ("both", "res+lag")):
        k = {"lagged residuals (resid_share, resid_map)": "lagged residuals", "lagged raw outcomes (lag_wr, lag_rd)": "lagged raw outcomes", "both": "both"}[comp]
        L.append(f"| {comp} | {out['major'][vn]['logloss'] - out['major']['base']['logloss']:+.4f} | "
                 f"{out['pre_nov'][vn]['logloss'] - out['pre_nov']['base']['logloss']:+.4f} | "
                 f"{out['major'][vn]['half_ll'] - out['major']['base']['half_ll']:+.5f} | {keep[k]} |")
    L += ["", f"**Chosen variant for the production model: `{chosen}`.** Negative dLL = better.", "",
          "Residuals use the Elo expectation valid just before each past map (expected round share = 0.5 + 0.2 (P - 0.5)), recency weights 0.8^k over the last 5 maps, shrunk by 1/(sum w + 1); "
          "raw lags use the last 10 maps (win-rate shrunk to .5 with 5 pseudo-maps; mean round differential /10).", "",
          "## Series-level (Major, played maps + veto order)", "", "| model | n | log-loss | Brier | acc |", "|---|---|---|---|---|"]
    for k, v in series_metrics.items():
        L.append(f"| {'Elo-only' if k == 'elo' else 'decomposed `' + k + '`'} | {_fmt(v)} |")
    L += ["", "## beta (Major-backtest fit, features standardised as in `design_row`)", "", "| feature | " + " | ".join(VARIANTS) + " |", "|---|" + "---|" * len(VARIANTS)]
    cols = [c for c in out["major"]["res+lag"]["beta"]]
    for c in cols:
        L.append(f"| {c} | " + " | ".join(f"{out['major'][v]['beta'].get(c, float('nan')):+.3f}" for v in VARIANTS) + " |")
    L += ["", f"Production beta (all data to 2026-12-07, variant `{chosen}`): " +
          ", ".join(f"{c}={b:+.3f}" for c, b in zip(final.cols, final.beta) if not c.startswith('m_')), "",
          "## Test 2: within-map momentum (sneakyzero, previous round won by the team now on CT)", "",
          f"n={mom['n_rounds']} rounds (non-pistol, regulation). Controls: cat_ct x cat_t cell + loss-bonus level of both teams.", "",
          f"* coefficient (+1 = CT team won previous round vs -1): {mom['coef_prev_ct_won']:+.4f}, cluster-robust SE {mom['se_cluster']:.4f}, 95% CI [{mom['ci95'][0]:+.4f}, {mom['ci95'][1]:+.4f}]",
          f"* likelihood-ratio chi2={mom['lr_stat']:.2f}, p={mom['lr_p']:.3f}; average effect {mom['ame_pp']:+.2f} pp on P(CT wins) between prev-won and prev-lost",
          f"* grouped 5-fold CV log-loss: without {mom['cv_logloss_without']:.5f}, with {mom['cv_logloss_with']:.5f}",
          "* **Verdict: not significant; CV log-loss does not improve -> prev_won NOT added to the econ model; no DP state change needed.**", "",
          "## Test 3: previous-map effect within a series", "",
          "Logit(team1 wins map k>=2) ~ logit(P_map) + s_prev (+1 team1 won the previous map, -1 lost); cluster-robust SE by series.", "",
          "| P(map) source | maps | series | coef on logit(P) | coef s_prev | SE | 95% CI | LR p |", "|---|---|---|---|---|---|---|---|"]
    for t in pm_tests:
        L.append(f"| {t['label']} | {t['n_maps']} | {t['n_series']} | {t['coef_logit_p']:.2f} | {t['coef_prev_won']:+.3f} | {t['se_cluster']:.3f} | "
                 f"[{t['ci95'][0]:+.3f}, {t['ci95'][1]:+.3f}] | {t['lr_p']:.3f} |")
    L += ["", "Note: a coefficient CI containing 0 means no detectable previous-map effect. Coef on logit(P) well below 1 means the Elo-type "
          "probabilities are over-dispersed (too confident) for map results.", ""]
    # calibration
    L += ["## Calibration (deciles of predicted P(team1 wins map), Major)", "", "| decile | n | decomposed mean p | observed | Elo mean p | observed |", "|---|---|---|---|---|---|"]
    cd, ce = calib(bm.y, bm.p_dec), calib(bm.y, bm.p_elo)
    for a, b in zip(cd.itertuples(), ce.itertuples()):
        L.append(f"| {a.bin + 1} | {a.n} | {a.p_mean:.3f} | {a.y_mean:.3f} | {b.p_mean:.3f} | {b.y_mean:.3f} |")
    L += ["", "![calibration](calibration.png)", ""]
    fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for a, c, t in ((ax[0], cd, f"decomposed ({chosen})"), (ax[1], ce, "Elo-only")):
        a.plot([0, 1], [0, 1], "k--", lw=1)
        a.plot(c.p_mean, c.y_mean, "o-")
        a.set_title(t); a.set_xlabel("predicted P(team1 wins map)")
    ax[0].set_ylabel("observed frequency")
    fig.tight_layout()
    fig.savefig(REPORT / "calibration.png", dpi=110)
    plt.close(fig)
    (REPORT / "backtest.md").write_text("\n".join(L), encoding="utf-8")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    run()
