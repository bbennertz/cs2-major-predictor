"""Live playoff updates.

    PYTHONPATH=src python -m cs2pred.live [--once] [--max-pages 6] [--cached-only] [--dry-run]

One pass: fetch (rate-limited, <= 6) HLTV match pages of undecided playoff matches whose teams are known,
parse status / veto / maps, write finished-series winners into ``results`` of config/bracket.yaml, and when
something new happened (veto published, a map finished, a series finished) run ``cs2pred.predict`` with an
automatic trigger. ``data/interim/live_state.json`` makes the pass idempotent.  Without ``--once`` it loops
every 10 minutes until every playoff slot has a result.

Not done (documented): the round model is NOT updated during the playoffs (no map-Elo update function is
exposed by RoundModel; history stays as of 2026-12-07), and the score of the map currently in progress is
ignored (parse_match only reads finished maps; the series DP uses maps_won of finished maps only).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path

import yaml

from cs2pred import predict as P
from cs2pred.dp.bracket_dp import load_bracket_yaml

STATE_PATH = P.ROOT / "data" / "interim" / "live_state.json"
LOOP_SECONDS = 600


# ------------------------------------------------------------------ bracket.yaml results (text-preserving)
def write_result(path: Path, slot: str, winner_id: int) -> bool:
    """Set ``results[slot] = winner_id`` without touching any other key/comment. Returns True if changed."""
    text = path.read_text(encoding="utf-8")
    cur = (yaml.safe_load(text) or {}).get("results") or {}
    if cur.get(slot) == winner_id:
        return False
    cur = {**cur, slot: int(winner_id)}
    block = "results:\n" + "".join(f"  {k}: {v}\n" for k, v in cur.items())
    # existing top-level `results:` entry = the line plus following indented / blank-then-indented lines
    m = re.search(r"^results:[^\n]*\n?(?:[ \t]+[^\n]*\n?)*", text, flags=re.M)
    if m:
        new = text[: m.start()] + block + text[m.end():]
    else:
        new = text + ("" if text.endswith("\n") else "\n") + block
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(new, encoding="utf-8")
    os.replace(tmp, path)
    return True


# ------------------------------------------------------------------ match page -> info
def classify(parsed: dict) -> str:
    st = (parsed.get("status") or "").lower()
    bo = parsed.get("best_of") or 3
    need = bo // 2 + 1
    w1, w2 = parsed.get("team1_maps_won"), parsed.get("team2_maps_won")
    if "over" in st or (w1 is not None and w2 is not None and max(w1, w2) >= need):
        return "over"
    if "live" in st or parsed.get("maps"):
        return "live"
    return "upcoming"


def played_order_maps(vetoes: list[dict]) -> list[str]:
    steps = sorted(vetoes, key=lambda s: s["step"])
    return [s["map_name"] for s in steps if s["action"] in ("pick", "decider")]


def fetch_info(client, match_id: int, refresh: bool = True) -> dict:
    from cs2pred.hltv.parse import parse_match

    html = client.get(f"/matches/{match_id}/x", refresh=refresh)
    pm = parse_match(html)
    if not pm.get("ok"):
        return {"ok": False}
    maps = pm.get("maps", [])
    vm = played_order_maps(pm.get("vetoes", []))
    return dict(
        ok=True, status=classify(pm), team1_id=pm["team1_id"], team2_id=pm["team2_id"],
        maps_won_1=pm.get("team1_maps_won") or 0, maps_won_2=pm.get("team2_maps_won") or 0,
        veto_maps=vm or None, best_of=pm.get("best_of"),
        played_maps=[m["map_name"] for m in maps],
        map_scores=[(m["map_name"], m["team1_score"], m["team2_score"]) for m in maps],
    )


def orient(info: dict, team_a: int) -> dict:
    """Map team1/team2 of the page onto the bracket's (team_a, team_b)."""
    swap = info["team1_id"] != team_a
    wa, wb = (info["maps_won_2"], info["maps_won_1"]) if swap else (info["maps_won_1"], info["maps_won_2"])
    return dict(maps_won_a=wa, maps_won_b=wb, veto_maps=info["veto_maps"], played_maps=info["played_maps"])


# ------------------------------------------------------------------ pass
def load_state(path: Path = STATE_PATH) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def save_state(state: dict, path: Path = STATE_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1), encoding="utf-8")
    os.replace(tmp, path)


def one_pass(client=None, bracket_path: Path = P.BRACKET_YAML, state_path: Path = STATE_PATH, max_pages: int = 6,
             cached_only: bool = False, dry_run: bool = False, run_predict=P.run, fetch=fetch_info) -> dict:
    cfg = load_bracket_yaml(bracket_path)
    ids = P.load_match_ids(bracket_path)
    names = P._names(bracket_path)
    slots = P.resolve_slot_teams(cfg)
    state = load_state(state_path)
    if client is None:
        from cs2pred.hltv.client import HLTVClient

        client = HLTVClient()
    todo = [m for m in cfg.matches if m.id not in cfg.results and slots[m.id] and m.id in ids][:max_pages]
    triggers: list[str] = []
    fetched = 0
    for m in todo:
        a, b = slots[m.id]
        try:
            info = fetch(client, ids[m.id], refresh=not cached_only)
        except Exception as e:  # network / cloudflare: skip this match this pass
            print(f"[live] {m.id}: fetch failed ({type(e).__name__}: {e})")
            continue
        fetched += 1
        if not info.get("ok"):
            continue
        o = orient(info, a)
        na, nb = names.get(a, str(a)), names.get(b, str(b))
        prev = state.get(m.id, {"veto": False, "maps_done": 0, "over": False})
        score = f"{na} {o['maps_won_a']}-{o['maps_won_b']} {nb}"
        n_done = len(info["played_maps"])
        if info["status"] == "over" and not prev["over"]:
            wa, wb = o["maps_won_a"], o["maps_won_b"]
            winner = a if wa > wb else b
            if not dry_run:
                write_result(bracket_path, m.id, winner)
            triggers.append(f"{m.id} final: {names.get(winner)} {max(wa, wb)}-{min(wa, wb)}")
            prev["over"] = True
        elif n_done > prev["maps_done"]:
            triggers.append(f"após mapa {n_done} {m.id} ({score})")
        if o["veto_maps"] and not prev["veto"]:
            triggers.append(f"veto {m.id} publicado")
        prev.update(veto=bool(o["veto_maps"]), maps_done=n_done, over=prev["over"] or info["status"] == "over",
                    status=info["status"], **{k: o[k] for k in ("maps_won_a", "maps_won_b", "veto_maps", "played_maps")})
        state[m.id] = prev
        print(f"[live] {m.id} {na} vs {nb}: {info['status']} {score} veto={'yes' if o['veto_maps'] else 'no'}")
    out = dict(triggers=triggers, fetched=fetched, predicted=None)
    if triggers and not dry_run:
        cfg = load_bracket_yaml(bracket_path)  # reload: results may have changed
        live = {s: {k: v for k, v in st.items() if k in ("maps_won_a", "maps_won_b", "veto_maps", "played_maps")}
                for s, st in state.items() if s not in cfg.results}
        res = run_predict("; ".join(triggers), live=live, bracket_path=bracket_path)
        out["predicted"] = [str(f) for f in res["files"]]
        print(f"[live] trigger: {'; '.join(triggers)} -> {out['predicted']}")
    if not dry_run:
        save_state(state, state_path)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--max-pages", type=int, default=6)
    ap.add_argument("--cached-only", action="store_true", help="use the HTML cache when a page is cached (no refresh)")
    ap.add_argument("--dry-run", action="store_true", help="no results/state/prediction writes")
    a = ap.parse_args(argv)
    while True:
        one_pass(max_pages=a.max_pages, cached_only=a.cached_only, dry_run=a.dry_run)
        cfg = load_bracket_yaml(P.BRACKET_YAML)
        if a.once or all(m.id in cfg.results for m in cfg.matches):
            break
        time.sleep(LOOP_SECONDS)


if __name__ == "__main__":
    main()
