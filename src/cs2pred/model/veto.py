"""Map-veto model: per-team ban/pick preferences + sequential softmax choice + exact enumeration.

Formats (inferred from data/processed/vetoes.parquet, see data/reports/model/veto.md):
  Bo1: ban x6 (actor pattern A A B B B A, as listed by HLTV), decider is the played map.
  Bo3: ban A, ban B, pick A, pick B, then two bans (``B A`` at PGL/Major/StarSeries/Masters events,
       ``A B`` at ESL/IEM/BLAST/Fissure/...), decider.  ``bo3_format`` selects ``"pgl"`` (default,
       the Major format) or ``"alt"``.
  Bo5: ban A, ban B, pick A, pick B, pick A, pick B, decider.
A is whoever acts first.  Team1 (HLTV left team) does NOT reliably start (29 % overall, 5 % at the
Singapore Major), so ``first=None`` (average over both orders) is the default.

Played order == pick order (verified: maps.parquet order equals pick order in all 331 Bo3), so the
returned sequences list maps in *played* order: first actor's pick, second actor's pick, ..., decider.

Choice model.  A team's *share* for a map is a recency-weighted (half-life ``hl`` days) count of its
earlier bans / picks, shrunk toward the global share with a Dirichlet prior of strength ``k``.  The
first ban is conditioned separately (counts of first bans shrunk toward the team's overall ban share).
At each step the actor picks among remaining maps with probability softmax(score/tau):
    ban :  score = log ban_share_self(m) + lam * log pick_share_opp(m)
    pick:  score = log pick_share_self(m) + mu  * log ban_share_opp(m)
Only vetoes strictly before ``asof`` are used.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

__all__ = [
    "VetoParams",
    "VetoModel",
    "veto_distribution",
    "map_set_distribution",
    "map_play_probabilities",
    "team_veto_profile",
    "default_model",
    "fit_params",
]

ROOT = Path(__file__).resolve().parents[3]
VETOES_PATH = ROOT / "data/processed/vetoes.parquet"
MATCHES_PATH = ROOT / "data/processed/matches.parquet"
PARAMS_PATH = ROOT / "data/interim/model/veto_params.json"
DAY = 86400.0

BAN, PICK, BAN1 = 0, 1, 2  # event kinds

# actor pattern per format: list of (action, actor) with actor 0 = first actor, 1 = second
_BO3_PGL = [("ban", 0), ("ban", 1), ("pick", 0), ("pick", 1), ("ban", 1), ("ban", 0)]
_BO3_ALT = [("ban", 0), ("ban", 1), ("pick", 0), ("pick", 1), ("ban", 0), ("ban", 1)]
_BO5 = [("ban", 0), ("ban", 1), ("pick", 0), ("pick", 1), ("pick", 0), ("pick", 1)]
_BO1 = [("ban", 0), ("ban", 0), ("ban", 1), ("ban", 1), ("ban", 1), ("ban", 0)]


def template(best_of: int, bo3_format: str = "pgl") -> list[tuple[str, int]]:
    if best_of == 1:
        return _BO1
    if best_of == 3:
        return _BO3_PGL if bo3_format == "pgl" else _BO3_ALT
    if best_of == 5:
        return _BO5
    raise ValueError("best_of must be 1, 3 or 5")


@dataclass
class VetoParams:
    hl: float = 45.0  # half-life, days
    k: float = 8.0  # Dirichlet prior strength
    tau_ban: float = 1.0
    tau_pick: float = 1.0
    lam: float = 0.0  # weight of opponent pick share in ban score
    mu: float = 0.0  # weight of opponent ban share in pick score
    bo3_format: str = "pgl"


def _ts(x) -> float:
    """Anything date-like -> UTC epoch seconds."""
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)
    if isinstance(x, str):
        x = datetime.fromisoformat(x.replace("Z", "+00:00"))
    if hasattr(x, "to_pydatetime"):
        x = x.to_pydatetime()
    if isinstance(x, datetime):
        if x.tzinfo is None:
            x = x.replace(tzinfo=timezone.utc)
        return x.timestamp()
    if isinstance(x, date):
        return datetime(x.year, x.month, x.day, tzinfo=timezone.utc).timestamp()
    raise TypeError(f"cannot interpret asof={x!r}")


class VetoModel:
    """Holds all vetoes; every query only looks at series strictly before ``asof``."""

    def __init__(self, vetoes: pl.DataFrame, matches: pl.DataFrame, params: VetoParams | None = None):
        self.p = params or VetoParams()
        m = matches.select("match_id", "date", "best_of").unique("match_id")
        v = vetoes.join(m, on="match_id").sort("date", "match_id", "step")
        self.maps_all = sorted(v["map_name"].unique().to_list())
        self.mi = {x: i for i, x in enumerate(self.maps_all)}
        self.series: list[dict] = []
        for (mid,), g in v.group_by(["match_id"], maintain_order=True):
            rows = g.sort("step").to_dicts()
            first = rows[0]["team_id"]
            teams = [r["team_id"] for r in rows if r["team_id"] is not None]
            other = next((t for t in teams if t != first), None)
            self.series.append(
                dict(
                    match_id=mid,
                    ts=g["date"][0].replace(tzinfo=timezone.utc).timestamp() if g["date"][0].tzinfo is None else g["date"][0].timestamp(),
                    best_of=int(g["best_of"][0]),
                    a=first,
                    b=other,
                    steps=[(r["team_id"], r["action"], self.mi[r["map_name"]]) for r in rows],
                )
            )
        self.series.sort(key=lambda s: (s["ts"], s["match_id"]))
        self.series_ts = np.array([s["ts"] for s in self.series])
        # event arrays: global and per team
        gt, gk, gm = [], [], []
        tev: dict[int, list] = {}
        tser: dict[int, list] = {}
        for s in self.series:
            nban = 0
            for team, act, mp in s["steps"]:
                if act == "decider":
                    continue
                kind = PICK if act == "pick" else (BAN1 if nban == 0 else BAN)
                nban += act == "ban"
                gt.append(s["ts"]); gk.append(kind); gm.append(mp)
                tev.setdefault(team, []).append((s["ts"], kind, mp))
            for team in {s["a"], s["b"]} - {None}:
                tser.setdefault(team, []).append(s["ts"])
        self.g_ts, self.g_kind, self.g_map = np.array(gt), np.array(gk, dtype=int), np.array(gm, dtype=int)
        self.t_ev = {t: tuple(np.array(c) for c in zip(*ev)) for t, ev in tev.items()}
        self.t_ev = {t: (a, b.astype(int), c.astype(int)) for t, (a, b, c) in self.t_ev.items()}
        self.t_ser = {t: np.array(v_) for t, v_ in tser.items()}
        self._cache: dict = {}

    # ------------------------------------------------------------------ pool
    def pool(self, asof) -> list[int]:
        """Maps present in >= half of the 30 most recent series before ``asof`` (sorted indices)."""
        t = _ts(asof)
        n = int(np.searchsorted(self.series_ts, t, side="left"))
        if n == 0:
            return list(range(len(self.maps_all)))
        recent = self.series[max(0, n - 30) : n]
        cnt = np.zeros(len(self.maps_all))
        for s in recent:
            for _, _, mp in s["steps"]:
                cnt[mp] += 1
        # every map appears once per series in its veto
        keep = np.where(cnt >= 0.5 * len(recent))[0]
        return [int(i) for i in keep]

    # ---------------------------------------------------------------- shares
    def _counts(self, ts, kind, mp, t_asof, pool_arr, hl):
        sel = ts < t_asof
        w = 0.5 ** ((t_asof - ts[sel]) / (hl * DAY))
        out = np.zeros((3, len(self.maps_all)))
        np.add.at(out, (kind[sel], mp[sel]), w)
        return out[:, pool_arr]

    def shares(self, team, asof, pool=None, k=None, hl=None) -> dict:
        """Shrunk (ban, pick, ban1) shares over ``pool`` (arrays summing to 1) + n_series."""
        t = _ts(asof)
        k = self.p.k if k is None else k
        hl = self.p.hl if hl is None else hl
        pool = self.pool(t) if pool is None else pool
        key = (team, t, tuple(pool), k, hl)
        if key in self._cache:
            return self._cache[key]
        parr = np.array(pool)
        gc = self._counts(self.g_ts, self.g_kind, self.g_map, t, parr, hl) + 1.0
        g_ban = (gc[BAN] + gc[BAN1]) / (gc[BAN] + gc[BAN1]).sum()
        g_pick = gc[PICK] / gc[PICK].sum()
        if team in self.t_ev:
            c = self._counts(*self.t_ev[team], t, parr, hl)
            n = int((self.t_ser[team] < t).sum())
        else:
            c = np.zeros((3, len(pool)))
            n = 0
        cb = c[BAN] + c[BAN1]
        ban = (cb + k * g_ban) / (cb.sum() + k)
        pick = (c[PICK] + k * g_pick) / (c[PICK].sum() + k)
        ban1 = (c[BAN1] + k * ban) / (c[BAN1].sum() + k)
        out = dict(ban=ban, pick=pick, ban1=ban1, n=n, g_ban=g_ban, g_pick=g_pick)
        self._cache[key] = out
        return out

    # -------------------------------------------------------------- choices
    def _weights(self, actor: dict, opp: dict, kind: str, params: VetoParams) -> np.ndarray:
        """Unnormalised choice weights exp(score/tau) over the pool."""
        if kind == "pick":
            s = np.log(actor["pick"]) + params.mu * np.log(opp["ban"])
            tau = params.tau_pick
        elif kind == "ban1":
            s = np.log(actor["ban1"]) + params.lam * np.log(opp["pick"])
            tau = params.tau_ban
        else:
            s = np.log(actor["ban"]) + params.lam * np.log(opp["pick"])
            tau = params.tau_ban
        s = s / tau
        return np.exp(s - s.max())

    def veto_distribution(
        self, team_a, team_b, best_of: int, asof, first: str | None = None, top_n: int | None = None
    ) -> list[tuple[float, list[str]]]:
        """P(ordered list of played maps).  ``first`` in {'a','b',None}: who acts first."""
        t = _ts(asof)
        pool = self.pool(t)
        tpl = template(best_of, self.p.bo3_format)
        if len(pool) != len(tpl) + 1:
            raise ValueError(f"pool of {len(pool)} maps incompatible with Bo{best_of} veto ({len(tpl)} steps)")
        sa, sb = self.shares(team_a, t, pool), self.shares(team_b, t, pool)
        orders = {"a": [(1.0, 0)], "b": [(1.0, 1)], None: [(0.5, 0), (0.5, 1)]}[first]
        total: dict[tuple[int, ...], float] = {}
        for w_order, starter in orders:
            teams = (sa, sb) if starter == 0 else (sb, sa)  # teams[0] acts first
            # weights per (step) precomputed
            wts = []
            nban = 0
            for act, actor in tpl:
                kind = "pick" if act == "pick" else ("ban1" if nban == 0 else "ban")
                nban += act == "ban"
                wts.append(self._weights(teams[actor], teams[1 - actor], kind, self.p))
            n = len(pool)
            states = {(((1 << n) - 1), ()): w_order}
            for (act, _), w in zip(tpl, wts):
                nxt: dict = {}
                for (mask, picks), pr in states.items():
                    avail = [i for i in range(n) if mask >> i & 1]
                    z = sum(w[i] for i in avail)
                    for i in avail:
                        q = pr * w[i] / z
                        key = (mask & ~(1 << i), picks + (i,) if act == "pick" else picks)
                        nxt[key] = nxt.get(key, 0.0) + q
                states = nxt
            for (mask, picks), pr in states.items():
                dec = [i for i in range(n) if mask >> i & 1]
                seq = picks + tuple(dec) if best_of != 1 else tuple(dec)
                total[seq] = total.get(seq, 0.0) + pr
        names = [self.maps_all[i] for i in pool]
        out = sorted(((p, [names[i] for i in s]) for s, p in total.items()), key=lambda x: -x[0])
        if top_n is not None:
            out = out[:top_n]
            z = sum(p for p, _ in out)
            out = [(p / z, s) for p, s in out]
        return out

    def map_play_probabilities(self, team_a, team_b, best_of: int, asof, first: str | None = None) -> dict[str, float]:
        res: dict[str, float] = {self.maps_all[i]: 0.0 for i in self.pool(asof)}
        for p, seq in self.veto_distribution(team_a, team_b, best_of, asof, first):
            for m in seq:
                res[m] += p
        return res

    def team_veto_profile(self, team_id, asof) -> pl.DataFrame:
        """Raw (unweighted) rates per map for the hub 'Times' page, plus the model's shrunk shares."""
        t = _ts(asof)
        pool = self.pool(t)
        parr = np.array(pool)
        n = int((self.t_ser.get(team_id, np.array([])) < t).sum())
        c = np.zeros((3, len(parr)))
        if team_id in self.t_ev:
            ts, kind, mp = self.t_ev[team_id]
            sel = ts < t
            full = np.zeros((3, len(self.maps_all)))
            np.add.at(full, (kind[sel], mp[sel]), 1.0)
            c = full[:, parr]
        n_first = c[BAN1].sum()
        sh = self.shares(team_id, t, pool)
        return pl.DataFrame(
            {
                "map": [self.maps_all[i] for i in pool],
                "ban_rate": (c[BAN] + c[BAN1]) / max(n, 1),
                "pick_rate": c[PICK] / max(n, 1),
                "first_ban_rate": c[BAN1] / max(n_first, 1),
                "n_series": [n] * len(pool),
                "ban_share": sh["ban"],
                "pick_share": sh["pick"],
            }
        )

    # ------------------------------------------------------------- fitting
    def decisions(self, series_idx: Sequence[int], k: float, hl: float):
        """Per-choice arrays for likelihood evaluation (7-map pools only)."""
        L_self, L_opp, avail, chosen, kind, ser = [], [], [], [], [], []
        for si in series_idx:
            s = self.series[si]
            if s["a"] is None or s["b"] is None:
                continue
            pool = self.pool(s["ts"])
            pos = {m: j for j, m in enumerate(pool)}
            sh = {s["a"]: self.shares(s["a"], s["ts"], pool, k, hl), s["b"]: self.shares(s["b"], s["ts"], pool, k, hl)}
            mask = np.ones(len(pool), bool)
            nban = 0
            for team, act, mp in s["steps"]:
                if act == "decider":
                    continue
                if mp not in pos:
                    break
                opp = s["b"] if team == s["a"] else s["a"]
                if act == "pick":
                    ls, lo, kd = np.log(sh[team]["pick"]), np.log(sh[opp]["ban"]), 1
                else:
                    ls = np.log(sh[team]["ban1"] if nban == 0 else sh[team]["ban"])
                    lo, kd = np.log(sh[opp]["pick"]), 0
                    nban += 1
                L_self.append(ls); L_opp.append(lo); avail.append(mask.copy())
                chosen.append(pos[mp]); kind.append(kd); ser.append(si)
                mask[pos[mp]] = False
        return dict(
            ls=np.array(L_self), lo=np.array(L_opp), avail=np.array(avail), chosen=np.array(chosen),
            kind=np.array(kind), ser=np.array(ser),
        )

    @staticmethod
    def choice_logprobs(d, tau_ban, tau_pick, lam, mu):
        pick = d["kind"] == 1
        tau = np.where(pick, tau_pick, tau_ban)[:, None]
        coef = np.where(pick, mu, lam)[:, None]
        s = (d["ls"] + coef * d["lo"]) / tau
        s = np.where(d["avail"], s, -np.inf)
        s = s - s.max(1, keepdims=True)
        lp = s - np.log(np.exp(s).sum(1, keepdims=True))
        return lp, s


def fit_params(model: VetoModel, train_idx: Sequence[int], ks=(2, 4, 8, 16, 32), hls=(30.0, 45.0, 90.0), verbose=False):
    """Grid over (k, hl); inner optimisation of (tau_ban, tau_pick, lam, mu) by NLL on train."""
    from scipy.optimize import minimize

    best = None
    grid = []
    for hl in hls:
        for k in ks:
            d = model.decisions(train_idx, k, hl)
            idx = np.arange(len(d["chosen"]))

            def nll(x):
                lp, _ = model.choice_logprobs(d, np.exp(x[0]), np.exp(x[1]), x[2], x[3])
                return -lp[idx, d["chosen"]].sum() / len(idx)

            r = minimize(nll, x0=[0.0, 0.0, 0.2, 0.0], method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-6, maxiter=600))
            grid.append((hl, k, float(r.fun)))
            if verbose:
                print(f"hl={hl} k={k} nll/choice={r.fun:.4f}")
            if best is None or r.fun < best[0]:
                best = (r.fun, hl, k, r.x)
    f, hl, k, x = best
    return VetoParams(hl=hl, k=float(k), tau_ban=float(np.exp(x[0])), tau_pick=float(np.exp(x[1])), lam=float(x[2]), mu=float(x[3])), f, grid


# -------------------------------------------------------------------- module API
_DEFAULT: VetoModel | None = None


def default_model() -> VetoModel:
    global _DEFAULT
    if _DEFAULT is None:
        params = VetoParams()
        if PARAMS_PATH.exists():
            params = VetoParams(**json.loads(PARAMS_PATH.read_text())["production"])
        _DEFAULT = VetoModel(pl.read_parquet(VETOES_PATH), pl.read_parquet(MATCHES_PATH), params)
    return _DEFAULT


def veto_distribution(team_a, team_b, best_of, asof, first=None, top_n=None, model: VetoModel | None = None):
    """list[(prob, [map,...])] over ordered played-map lists; sums to 1 (renormalised after top_n)."""
    return (model or default_model()).veto_distribution(team_a, team_b, best_of, asof, first, top_n)


def map_set_distribution(team_a, team_b, best_of, asof, first=None, top_n=None,
                         model: VetoModel | None = None) -> list[tuple[float, list[str]]]:
    """list[(prob, sorted maps)] over UNORDERED map pools of the series; sums to 1.

    With independent maps the series win probability is symmetric in map order
    (Bo3: p1p2 + p1p3 + p2p3 - 2p1p2p3), so for P(series) only the set matters. Order only
    changes the score distribution (e.g. whether the decider is played).
    """
    agg: dict[tuple[str, ...], float] = {}
    for p, seq in (model or default_model()).veto_distribution(team_a, team_b, best_of, asof, first, None):
        key = tuple(sorted(seq))
        agg[key] = agg.get(key, 0.0) + p
    out = sorted(((p, list(k)) for k, p in agg.items()), key=lambda x: -x[0])
    if top_n is not None:
        out = out[:top_n]
        s = sum(p for p, _ in out)
        out = [(p / s, m) for p, m in out]
    return out


def map_play_probabilities(team_a, team_b, best_of, asof, first=None, model: VetoModel | None = None):
    return (model or default_model()).map_play_probabilities(team_a, team_b, best_of, asof, first)


def team_veto_profile(team_id, asof, model: VetoModel | None = None) -> pl.DataFrame:
    return (model or default_model()).team_veto_profile(team_id, asof)


# -------------------------------------------------------------------- evaluation / report
SINGAPORE_EVENTS = (8302, 9303, 9304)


def _binary_logloss(p, y):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def run_report() -> dict:
    """Fit on pre-Major series, evaluate on Singapore, write interim params + report."""
    vet, mat = pl.read_parquet(VETOES_PATH), pl.read_parquet(MATCHES_PATH)
    model = VetoModel(vet, mat)
    ev = dict(zip(mat["match_id"], mat["event_id"]))
    test_idx = [i for i, s in enumerate(model.series) if ev[s["match_id"]] in SINGAPORE_EVENTS]
    train_idx = [i for i, s in enumerate(model.series) if ev[s["match_id"]] not in SINGAPORE_EVENTS]
    # train is chronological but includes series after the Major's first match; keep simple split by event
    params, train_nll, grid = fit_params(model, train_idx)
    model.p = params
    d = model.decisions(test_idx, params.k, params.hl)
    lp, s = model.choice_logprobs(d, params.tau_ban, params.tau_pick, params.lam, params.mu)
    n = len(d["chosen"])
    ar = np.arange(n)
    m_lp = lp[ar, d["chosen"]]
    avail = d["avail"]
    u_lp = -np.log(avail.sum(1))
    g_lp = np.empty(n)
    for j in range(n):
        si = d["ser"][j]
        t = model.series[si]["ts"]
        pool = model.pool(t)
        g = model.shares(-1, t, pool, k=1e9)  # unknown team -> pure global shares
        base = g["g_pick"] if d["kind"][j] == 1 else g["g_ban"]
        b = np.where(avail[j], base, 0.0)
        g_lp[j] = np.log(b[d["chosen"][j]] / b.sum())
    acc = lambda sc: (np.where(avail, sc, -np.inf).argmax(1) == d["chosen"])
    rows = []
    for name, sel in (("all choices", np.ones(n, bool)), ("bans", d["kind"] == 0), ("picks", d["kind"] == 1)):
        rows.append(
            dict(
                subset=name, n=int(sel.sum()),
                ll_model=m_lp[sel].mean(), ll_global=g_lp[sel].mean(), ll_uniform=u_lp[sel].mean(),
                acc_model=acc(s)[sel].mean(),
                acc_global=float("nan"),
                acc_uniform=float((1 / avail.sum(1))[sel].mean()),
            )
        )
    # global-frequency accuracy: argmax of global share among available
    gacc = []
    for j in range(n):
        si = d["ser"][j]
        t = model.series[si]["ts"]
        g = model.shares(-1, t, model.pool(t), k=1e9)
        base = g["g_pick"] if d["kind"][j] == 1 else g["g_ban"]
        gacc.append(np.where(avail[j], base, -1).argmax() == d["chosen"][j])
    gacc = np.array(gacc)
    for r, sel in zip(rows, (np.ones(n, bool), d["kind"] == 0, d["kind"] == 1)):
        r["acc_global"] = float(gacc[sel].mean())

    # P(map played): binary log-loss over (series, map)
    pm, pu, pg, ys = [], [], [], []
    pm_none = []
    for si in test_idx:
        sr = model.series[si]
        if sr["b"] is None:
            continue
        t = sr["ts"]
        pool = model.pool(t)
        names = [model.maps_all[i] for i in pool]
        played = {model.maps_all[mp] for tm, act, mp in sr["steps"] if act == "pick" or act == "decider"} if sr["best_of"] != 1 else {
            model.maps_all[mp] for tm, act, mp in sr["steps"] if act == "decider"
        }
        pp = model.map_play_probabilities(sr["a"], sr["b"], sr["best_of"], t, first="a")
        pn = model.map_play_probabilities(sr["a"], sr["b"], sr["best_of"], t, first=None)
        # global play frequency from earlier series of the same best_of
        prev = [x for x in model.series[: np.searchsorted(model.series_ts, t)] if x["best_of"] == sr["best_of"]]
        cnt = {m: 1.0 for m in names}
        for x in prev:
            for tm, act, mp in x["steps"]:
                if (act in ("pick", "decider")) if x["best_of"] != 1 else act == "decider":
                    if model.maps_all[mp] in cnt:
                        cnt[model.maps_all[mp]] += 1.0
        npl = {1: 1, 3: 3, 5: 5}[sr["best_of"]]
        for m in names:
            pm.append(pp[m]); pm_none.append(pn[m]); pu.append(npl / len(names))
            pg.append(cnt[m] / (len(prev) + 2.0)); ys.append(m in played)
    play = dict(
        model_first_known=_binary_logloss(pm, ys), model_first_none=_binary_logloss(pm_none, ys),
        uniform=_binary_logloss(pu, ys), global_freq=_binary_logloss(pg, ys), n=len(ys),
    )

    # production params: refit on everything
    prod, prod_nll, _ = fit_params(model, list(range(len(model.series))))
    out_dir = ROOT / "data/interim/model"
    out_dir.mkdir(parents=True, exist_ok=True)
    PARAMS_PATH.write_text(json.dumps(dict(train=asdict(params), production=asdict(prod), train_nll=train_nll, prod_nll=prod_nll), indent=1))
    pl.DataFrame(rows).write_parquet(out_dir / "veto_eval.parquet")
    pl.DataFrame(grid, schema=["hl", "k", "train_nll"], orient="row").write_csv(out_dir / "veto_grid.csv")
    return dict(rows=rows, play=play, params=params, prod=prod, grid=grid, n_train=len(train_idx), n_test=len(test_idx), model=model)


if __name__ == "__main__":
    r = run_report()
    for row in r["rows"]:
        print(row)
    print(r["play"]); print(r["params"]); print(r["prod"])
