"""End-to-end prediction pipeline: pairwise table -> bracket -> live series, written as append-only snapshots.

    PYTHONPATH=src python -m cs2pred.predict --trigger "pre-QF (baseline)" [--asof ISO] [--dry-run]

Three files share one UTC timestamp: ``pairwise_<ts>.parquet``, ``bracket_<ts>.parquet``, ``series_<ts>.parquet``
(see CONTRACTS.md).  Existing snapshots are never overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

import pandas as pd

from cs2pred.dp.bracket_dp import BracketConfig, bracket_probs, load_bracket_yaml
from cs2pred.dp.series_dp import series_score_distribution, series_win_prob

ROOT = Path(__file__).resolve().parents[2]
PRED_DIR = ROOT / "data" / "predictions"
BRACKET_YAML = ROOT / "config" / "bracket.yaml"
MODEL_DIR = ROOT / "data" / "interim" / "model"

PMap = Callable[[int, int, str], float]  # (team_a, team_b, map) -> P(a wins map)
VetoFn = Callable[[int, int, int], list]  # (team_a, team_b, best_of) -> [(prob, [maps in order])]


# ------------------------------------------------------------------ helpers
def _sha(*paths: Path) -> str:
    h = hashlib.sha1()
    for p in paths:
        if p.exists():
            h.update(p.read_bytes())
    return h.hexdigest()[:7]


def model_version(day: str | None = None) -> str:
    day = day or datetime.now(timezone.utc).strftime("%Y%m%d")
    rm = _sha(MODEL_DIR / "round_model.npz", MODEL_DIR / "round_model.json")
    vp = _sha(MODEL_DIR / "veto_params.json")
    return f"rm-{rm}_vp-{vp}_{day}"


def _flip_maps(maps: list[dict]) -> list[dict]:
    return [{"map": m["map"], "p_played": m["p_played"], "p_a_map": 1.0 - m["p_a_map"]} for m in maps]


def _play_probs(vdist: Sequence[tuple[float, Sequence[str]]]) -> dict[str, float]:
    out: dict[str, float] = {}
    for p, seq in vdist:
        for m in set(seq):
            out[m] = out.get(m, 0.0) + p
    return out


# ------------------------------------------------------------------ pairwise
def compute_pairwise(
    teams: Sequence[int],
    p_map: PMap,
    veto_fn: VetoFn,
    pool: Sequence[str],
    generated_at: str,
    version: str,
) -> pd.DataFrame:
    """Every ordered pair x best_of in {3, 5}. Each unordered pair is computed once (a<b) and mirrored."""
    pm_cache: dict[tuple[int, int, str], float] = {}

    def pm(a: int, b: int, m: str) -> float:
        if (a, b, m) not in pm_cache:
            v = float(p_map(a, b, m))
            pm_cache[(a, b, m)] = v
            pm_cache[(b, a, m)] = 1.0 - v
        return pm_cache[(a, b, m)]

    rows = []
    ts = sorted(teams)
    for i, a in enumerate(ts):
        for b in ts[i + 1 :]:
            pmap = {m: pm(a, b, m) for m in pool}
            for bo in (3, 5):
                vd = veto_fn(a, b, bo)
                need = bo // 2 + 1
                sd = series_score_distribution(pmap, vd, bo)
                p_a = float(sum(p for (x, _), p in sd.items() if x == need))
                pl_ = _play_probs(vd)
                maps = [{"map": m, "p_played": float(pl_.get(m, 0.0)), "p_a_map": float(pmap[m])} for m in pool]
                for (x, y, pa, sdist, mj) in (
                    (a, b, p_a, sd, maps),
                    (b, a, 1.0 - p_a, {(y_, x_): p for (x_, y_), p in sd.items()}, _flip_maps(maps)),
                ):
                    row = dict(team_a=x, team_b=y, best_of=bo, p_a=pa)
                    if bo == 3:
                        row.update(p_2_0=sdist.get((2, 0), 0.0), p_2_1=sdist.get((2, 1), 0.0),
                                   p_1_2=sdist.get((1, 2), 0.0), p_0_2=sdist.get((0, 2), 0.0))
                    else:
                        row.update(p_2_0=float("nan"), p_2_1=float("nan"), p_1_2=float("nan"), p_0_2=float("nan"))
                    row["score_json"] = json.dumps({f"{k[0]}-{k[1]}": v for k, v in sorted(sdist.items())})
                    row["maps_json"] = json.dumps(mj)
                    row["generated_at"] = generated_at
                    row["model_version"] = version
                    rows.append(row)
    df = pd.DataFrame(rows)
    df["team_a"] = df["team_a"].astype("int64")
    df["team_b"] = df["team_b"].astype("int64")
    df["best_of"] = df["best_of"].astype("int8")
    check_pairwise(df)
    return df


def check_pairwise(df: pd.DataFrame, tol: float = 1e-9) -> None:
    key = df.set_index(["team_a", "team_b", "best_of"])["p_a"]
    for (a, b, bo), p in key.items():
        if abs(p + key[(b, a, bo)] - 1.0) > tol:
            raise AssertionError(f"p({a},{b},Bo{bo}) + p({b},{a}) != 1")


# ------------------------------------------------------------------ bracket
def p_series_from_pairwise(df: pd.DataFrame, overrides: Mapping[tuple[int, int, int], float] | None = None):
    d = {(int(a), int(b), int(bo)): float(p) for a, b, bo, p in zip(df.team_a, df.team_b, df.best_of, df.p_a)}
    for (a, b, bo), p in (overrides or {}).items():
        d[(a, b, bo)] = p
        d[(b, a, bo)] = 1.0 - p

    def f(a, b, bo):
        return d[(int(a), int(b), int(bo))]

    return f


def compute_bracket(cfg: BracketConfig, pairwise: pd.DataFrame, generated_at: str, version: str, trigger: str,
                    overrides=None) -> pd.DataFrame:
    teams = [int(t) for t in cfg.teams()]
    out = bracket_probs(teams, None, p_series_from_pairwise(pairwise, overrides), config=cfg)
    out["team"] = out["team"].astype("int64")
    out["generated_at"] = generated_at
    out["model_version"] = version
    out["trigger"] = trigger
    return out


def check_bracket_sums(df: pd.DataFrame, tol: float = 1e-6) -> dict[str, float]:
    sums = {c: float(df[c].sum()) for c in ("p_sf", "p_final", "p_champion", "p_third")}
    exp = {"p_sf": 4.0, "p_final": 2.0, "p_champion": 1.0, "p_third": 1.0}
    for c, v in sums.items():
        if abs(v - exp[c]) > tol:
            raise AssertionError(f"{c} sums to {v}, expected {exp[c]}")
    return sums


# ------------------------------------------------------------------ series (scheduled / ongoing)
def resolve_slot_teams(cfg: BracketConfig) -> dict[str, tuple[int, int] | None]:
    """slot -> (team_a, team_b) if both known (literal or decided through ``results``)."""
    winners: dict[str, int] = {}
    losers: dict[str, int] = {}
    out: dict[str, tuple[int, int] | None] = {}

    def src(s):
        if isinstance(s, str) and len(s) > 2 and s[1] == ":" and s[0] in "WL":
            return (winners if s[0] == "W" else losers).get(s[2:])
        return int(s)

    for m in cfg.matches:
        a, b = src(m.a), src(m.b)
        out[m.id] = (a, b) if a is not None and b is not None else None
        if m.id in cfg.results and out[m.id]:
            w = int(cfg.results[m.id])
            winners[m.id] = w
            losers[m.id] = b if w == a else a
    return out


def compute_series(
    cfg: BracketConfig,
    match_ids: Mapping[str, int],
    p_map: PMap,
    veto_fn: VetoFn,
    pool: Sequence[str],
    generated_at: str,
    version: str,
    live: Mapping[str, dict] | None = None,
) -> pd.DataFrame:
    """One row per undecided match with known teams.

    ``live[slot]`` may hold ``veto_maps`` (real played-order map list), ``maps_won_a``/``maps_won_b``
    (oriented like the bracket's team_a/team_b), ``played_maps`` (maps already finished, in order),
    ``match_id``.
    """
    live = live or {}
    teams = resolve_slot_teams(cfg)
    rows = []
    for m in cfg.matches:
        if m.id in cfg.results or teams[m.id] is None:
            continue
        a, b = teams[m.id]
        info = live.get(m.id, {})
        wa, wb = int(info.get("maps_won_a", 0) or 0), int(info.get("maps_won_b", 0) or 0)
        if info.get("swap"):
            wa, wb = wb, wa
        real = info.get("veto_maps")
        if real:
            vd, src = [(1.0, list(real))], "real"
        else:
            vd, src = veto_fn(a, b, m.best_of), "model"
            played = list(info.get("played_maps") or [])
            if played:
                k = len(played)
                sel = [(p, s) for p, s in vd if list(s[:k]) == played]
                tot = sum(p for p, _ in sel)
                if tot > 0:
                    vd = [(p / tot, s) for p, s in sel]
                else:
                    rest = [x for x in vd[0][1] if x not in played]
                    vd = [(1.0, played + rest)]
        maps_in_play = {x for _, s in vd for x in s}
        pmap = {x: float(p_map(a, b, x)) for x in maps_in_play}
        p_a = series_win_prob(pmap, vd, m.best_of, wa, wb)
        pl_ = _play_probs(vd)
        mj = [{"map": x, "p_played": pl_[x], "p_a_map": pmap[x]} for x in sorted(maps_in_play)]
        rows.append(dict(
            match_id=int(match_ids.get(m.id) or 0) or None, slot=m.id, team_a=a, team_b=b, best_of=m.best_of,
            p_a=float(p_a), maps_json=json.dumps(mj), maps_won_a=wa, maps_won_b=wb, veto_source=src,
            generated_at=generated_at, model_version=version,
        ))
    cols = ["match_id", "slot", "team_a", "team_b", "best_of", "p_a", "maps_json", "maps_won_a", "maps_won_b",
            "veto_source", "generated_at", "model_version"]
    df = pd.DataFrame(rows, columns=cols)
    df["match_id"] = df["match_id"].astype("Int64")
    for c in ("team_a", "team_b"):
        df[c] = df[c].astype("int64")
    return df


# ------------------------------------------------------------------ snapshots
def write_snapshot(tables: Mapping[str, pd.DataFrame], ts: str, out_dir: Path = PRED_DIR) -> list[Path]:
    """Atomic, append-only: write tmp files, then rename; refuses if any target already exists."""
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = {k: out_dir / f"{k}_{ts}.parquet" for k in tables}
    for p in targets.values():
        if p.exists():
            raise FileExistsError(f"snapshot already exists: {p}")
    tmps = {}
    try:
        for k, df in tables.items():
            tmp = out_dir / f".{k}_{ts}.parquet.tmp"
            df.to_parquet(tmp, index=False)
            tmps[k] = tmp
        for k, tmp in tmps.items():
            if targets[k].exists():  # os.rename raises on Windows, but be explicit on POSIX too
                raise FileExistsError(str(targets[k]))
            os.rename(tmp, targets[k])
    finally:
        for tmp in tmps.values():
            if tmp.exists():
                tmp.unlink()
    return list(targets.values())


def unique_ts(out_dir: Path = PRED_DIR) -> str:
    while True:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        if not any(out_dir.glob(f"*_{ts}.parquet")):
            return ts
        time.sleep(1.0)


# ------------------------------------------------------------------ real model wiring
def real_functions(asof: str):
    from cs2pred.model import veto as V
    from cs2pred.model.round_model import load_model

    rm = load_model()
    vm = V.default_model()
    pool = [vm.maps_all[i] for i in vm.pool(asof)]

    def p_map(a, b, m):
        return rm.p_map(a, b, m, asof)

    def veto_fn(a, b, bo):
        return V.veto_distribution(a, b, bo, asof)

    return p_map, veto_fn, pool


def load_match_ids(path: Path = BRACKET_YAML) -> dict[str, int]:
    import yaml

    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    st, out = d["stages"], {}
    for m in st["quarterfinals"]["matches"] + st["semifinals"]["matches"]:
        if m.get("match_id"):
            out[m["slot"]] = int(m["match_id"])
    if st["final"].get("match_id"):
        out["FINAL"] = int(st["final"]["match_id"])
    if st.get("third_place", {}).get("match_id"):
        out["THIRD"] = int(st["third_place"]["match_id"])
    return out


def run(trigger: str, asof: str | None = None, dry_run: bool = False, live: Mapping[str, dict] | None = None,
        bracket_path: Path = BRACKET_YAML, out_dir: Path = PRED_DIR, funcs=None) -> dict:
    t0 = time.time()
    now = datetime.now(timezone.utc)
    asof = asof or now.isoformat()
    generated_at = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    version = model_version(now.strftime("%Y%m%d"))
    cfg = load_bracket_yaml(bracket_path)
    teams = [int(t) for t in cfg.teams()]
    p_map, veto_fn, pool = funcs or real_functions(asof)
    pw = compute_pairwise(teams, p_map, veto_fn, pool, generated_at, version)
    overrides = {}
    series = compute_series(cfg, load_match_ids(bracket_path), p_map, veto_fn, pool, generated_at, version, live)
    for r in series.itertuples():  # in-progress / real-veto series refine the bracket's p for that very match
        overrides[(int(r.team_a), int(r.team_b), int(r.best_of))] = float(r.p_a)
    br = compute_bracket(cfg, pw, generated_at, version, trigger, overrides)
    sums = check_bracket_sums(br)
    res = dict(pairwise=pw, bracket=br, series=series, sums=sums, files=[], seconds=time.time() - t0, version=version)
    for df in (pw, br, series):  # CONTRACTS: generated_at is a UTC datetime, not text
        if "generated_at" in df.columns and len(df):
            df["generated_at"] = pd.to_datetime(df["generated_at"], utc=True)
    if not dry_run:
        ts = unique_ts(out_dir)
        res["ts"] = ts
        res["files"] = write_snapshot({"pairwise": pw, "bracket": br, "series": series}, ts, out_dir)
        res["seconds"] = time.time() - t0
    return res


def _names(path: Path = BRACKET_YAML) -> dict[int, str]:
    import yaml

    d = yaml.safe_load(path.read_text(encoding="utf-8"))
    out = {}
    for m in d["stages"]["quarterfinals"]["matches"]:
        for k in ("team1", "team2"):
            out[int(m[k]["id"])] = m[k]["name"]
    return out


def summarize(res: dict, names: Mapping[int, str]) -> str:
    br = res["bracket"].copy()
    br["team"] = br["team"].map(lambda t: names.get(int(t), str(t)))
    lines = [f"model_version {res['version']}  runtime {res['seconds']:.1f}s", "sums: " + json.dumps({k: round(v, 6) for k, v in res["sums"].items()}),
             br.sort_values("p_champion", ascending=False)[["team", "p_sf", "p_final", "p_champion", "p_third"]]
             .to_string(index=False, float_format=lambda x: f"{x:.3f}")]
    for r in res["series"].itertuples():
        mj = json.loads(r.maps_json)
        top = sorted(mj, key=lambda x: -x["p_played"])[:4]
        lines.append(f"{r.slot} {names.get(r.team_a)} vs {names.get(r.team_b)} Bo{r.best_of}: P({names.get(r.team_a)})={r.p_a:.3f} "
                     f"[{r.veto_source}, {r.maps_won_a}-{r.maps_won_b}]  maps: "
                     + ", ".join(f"{x['map']} {x['p_played']:.2f} (pA {x['p_a_map']:.2f})" for x in top))
    for f in res["files"]:
        lines.append(f"wrote {f}")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trigger", required=True)
    ap.add_argument("--asof", default=None, help="ISO timestamp for point-in-time features (default now)")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    res = run(a.trigger, a.asof, a.dry_run)
    print(summarize(res, _names()))


if __name__ == "__main__":
    main()
