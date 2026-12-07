"""Resumable HLTV collection pipeline.

    python -m cs2pred.hltv.collect --start 2026-09-07 --end 2026-12-07

Run from repo root with PYTHONPATH=src. Steps:
 1. Page /results?stars=1&offset=N (newest first) until the date window is passed. (HLTV answers the
    startDate/endDate query parameters with a Cloudflare challenge, so the window is applied client-side.)
 2. Series-level results before --start (down to --warmup-start) -> interim/hltv/warmup_results.parquet.
 3. Every PGL Major Singapore 2026 match (all stages, any stars) via /results?event=<id>.
 4. One match page per in-scope match; parsed result appended to interim/hltv/parsed_matches.jsonl
    (the checkpoint: re-runs skip ids already there; HTML is also disk-cached by HLTVClient).
 5. Build processed/{matches,vetoes,maps,rounds,player_map_stats}.parquet and interim/hltv/events.csv.

/stats/matches/... pages (round history, economy) are not fetched: Cloudflare challenges them (see parse.py),
so rounds.parquet is written with the contract schema but zero rows.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import polars as pl

from .client import ROOT, CloudflareBlocked, HLTVClient
from .parse import parse_match, parse_results

log = logging.getLogger("hltv.collect")

INTERIM = ROOT / "data" / "interim" / "hltv"
PROCESSED = ROOT / "data" / "processed"
CHECKPOINT = INTERIM / "parsed_matches.jsonl"
MAJOR_PREFIX = "PGL Major Singapore 2026"
MAJOR_SEED_EVENT_IDS = (8302,)  # main event page; Stage 1/2 ids are discovered from match pages


HALF_COLS = ("team1_ct_rounds", "team1_t_rounds", "team2_ct_rounds", "team2_t_rounds",
             "team1_ot_rounds", "team2_ot_rounds")


def reparse_from_cache(client: HLTVClient) -> dict:
    """Re-parse every checkpointed match from the HTML cache (never touches the network) and rewrite the
    checkpoint. Records whose page is not in the cache are kept unchanged and counted."""
    done = load_checkpoint()
    new, missing, failed, bad_sum = {}, 0, 0, 0
    for mid, old in done.items():
        url = old.get("url")
        if not url or not client._cache_path(url if url.startswith("http") else "https://www.hltv.org" + url).exists():
            missing += 1
            new[mid] = old
            continue
        m = parse_match(client.get(url))
        if not m.get("ok"):
            failed += 1
            new[mid] = old
            continue
        m.update(match_id=mid, stars=old.get("stars"), url=url)
        for mp in m["maps"]:
            if mp.get("team1_ct_rounds") is None:
                bad_sum += 1
                continue
            t1 = mp["team1_ct_rounds"] + mp["team1_t_rounds"] + mp["team1_ot_rounds"]
            t2 = mp["team2_ct_rounds"] + mp["team2_t_rounds"] + mp["team2_ot_rounds"]
            if (t1, t2) != (mp["team1_score"], mp["team2_score"]):
                bad_sum += 1
        new[mid] = m
    tmp = CHECKPOINT.with_suffix(".jsonl.new")
    with open(tmp, "w", encoding="utf-8") as f:
        for r in new.values():
            f.write(json.dumps(r, default=_ser, ensure_ascii=False) + "\n")
    tmp.replace(CHECKPOINT)
    stats = dict(matches=len(new), missing_from_cache=missing, unparseable=failed, maps_bad_or_missing_half=bad_sum)
    log.info("reparse: %s", stats)
    return stats


def _dt(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def _day(s: str) -> datetime:
    return datetime.combine(date.fromisoformat(s), datetime.min.time(), tzinfo=timezone.utc)


# ------------------------------------------------------------------ listing
def list_results(client: HLTVClient, query: str, stop_before: datetime | None = None, max_pages: int = 60) -> list[dict]:
    """Paginate /results?<query>&offset=N newest-first, stopping once a page is entirely before stop_before."""
    rows: list[dict] = []
    offset = 0
    for _ in range(max_pages):
        url = f"/results?{query}" + (f"&offset={offset}" if offset else "")
        page = parse_results(client.get(url))
        res = page["results"]
        rows += res
        log.info("listing %s -> %d rows (total %s)", url, len(res), page["total"])
        if not res or (page["total"] is not None and offset + 100 >= page["total"]):
            break
        if stop_before and all(r["date_utc"] and r["date_utc"] < stop_before for r in res):
            break
        offset += 100
    return rows


# ------------------------------------------------------------------ checkpoint
def load_checkpoint() -> dict[int, dict]:
    done: dict[int, dict] = {}
    if CHECKPOINT.exists():
        for ln in CHECKPOINT.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    d = json.loads(ln)
                except json.JSONDecodeError:  # partial last line from an interrupted run
                    log.warning("ignoring corrupt checkpoint line")
                    continue
                done[d["match_id"]] = d  # dict keyed by match_id => duplicates collapse (last wins)
    return done


def _ser(o):
    if isinstance(o, datetime):
        return o.isoformat()
    raise TypeError(type(o))


def append_checkpoint(rec: dict) -> None:
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=_ser, ensure_ascii=False) + "\n")


# ------------------------------------------------------------------ fetching
def fetch_match(client: HLTVClient, row: dict, block_waits=(120, 300, 600)) -> dict | None:
    for i in range(len(block_waits) + 1):
        try:
            m = parse_match(client.get(row["url"]))
            break
        except CloudflareBlocked:
            if i == len(block_waits):
                raise
            log.warning("Cloudflare challenge on %s, sleeping %ds", row["url"], block_waits[i])
            time.sleep(block_waits[i])
    if not m.get("ok"):
        log.warning("match %s: could not parse teams, skipped", row["match_id"])
        return None
    m["match_id"] = row["match_id"]
    m["stars"] = row["stars"]
    m["url"] = row["url"]
    return m


def discover_major_event_ids(client: HLTVClient, rows: list[dict]) -> set[int]:
    ids = set(MAJOR_SEED_EVENT_IDS)
    seen_names: set[str] = set()
    for r in rows:
        n = r.get("event_name") or ""
        if n.startswith(MAJOR_PREFIX) and n not in seen_names:
            seen_names.add(n)
            m = parse_match(client.get(r["url"]))
            if m.get("event_id"):
                ids.add(m["event_id"])
                log.info("major event %r -> id %s", n, m["event_id"])
    return ids


# ------------------------------------------------------------------ build tables
def _i(x):
    return None if x is None else int(x)


def build_tables(start: datetime, end: datetime) -> dict[str, pl.DataFrame]:
    recs = [r for r in load_checkpoint().values() if r.get("date_utc")]
    recs = [r for r in recs if start <= _dt(r["date_utc"]) < end + timedelta(days=1)]
    M, V, MP, PL = [], [], [], []
    for r in recs:
        t1, t2 = r["team1_id"], r["team2_id"]
        w1, w2 = r.get("team1_maps_won"), r.get("team2_maps_won")
        if r.get("best_of") == 1 and r.get("maps"):  # HLTV shows the round score for Bo1; normalise to maps won
            mm = r["maps"][0]
            w1, w2 = (1, 0) if mm["team1_score"] > mm["team2_score"] else (0, 1)
        winner = None
        if w1 is not None and w2 is not None and w1 != w2:
            winner = t1 if w1 > w2 else t2
        d = _dt(r["date_utc"])
        M.append(dict(match_id=r["match_id"], date=d, event_id=r["event_id"], event_name=r["event_name"],
                      stage=r.get("stage"), team1_id=t1, team2_id=t2, team1_name=r["team1_name"],
                      team2_name=r["team2_name"], best_of=r.get("best_of"), team1_maps_won=w1,
                      team2_maps_won=w2, winner_id=winner, demo_url=r.get("demo_url"), stars=r.get("stars")))
        for v in r.get("vetoes", []):
            V.append(dict(match_id=r["match_id"], step=v["step"], team_id=v["team_id"], action=v["action"],
                          map_name=v["map_name"]))
        for m in r.get("maps", []):
            if m["map_id"] is None:
                continue
            s1, s2 = m["team1_score"], m["team2_score"]
            MP.append(dict(map_id=m["map_id"], match_id=r["match_id"], map_number=m["map_number"],
                           map_name=m["map_name"], team1_id=t1, team2_id=t2, team1_score=s1, team2_score=s2,
                           team1_start_side=m["team1_start_side"], winner_id=t1 if s1 > s2 else t2, date=d,
                           **{k: m.get(k) for k in HALF_COLS}))
            rows = r.get("players", {}).get(str(m["map_id"]), [])
            if len(rows) != 10:
                log.warning("map %s (match %s): %d players", m["map_id"], r["match_id"], len(rows))
            for p in rows:
                PL.append(dict(map_id=m["map_id"], player_id=p["player_id"], player_name=p["player_name"],
                               team_id=p["team_id"], kills=p["kills"], deaths=p["deaths"], assists=None,
                               adr=p["adr"], kast=p["kast"], rating=p["rating"],
                               rating_version=p.get("rating_version")))
    S = pl.Schema
    matches = pl.DataFrame(M, schema_overrides={
        "match_id": pl.Int64, "date": pl.Datetime("us", "UTC"), "event_id": pl.Int64, "team1_id": pl.Int64,
        "team2_id": pl.Int64, "best_of": pl.Int8, "team1_maps_won": pl.Int8, "team2_maps_won": pl.Int8,
        "winner_id": pl.Int64, "stars": pl.Int8, "stage": pl.String, "demo_url": pl.String},
        infer_schema_length=None) if M else pl.DataFrame()
    vetoes = pl.DataFrame(V, schema={"match_id": pl.Int64, "step": pl.Int8, "team_id": pl.Int64,
                                     "action": pl.String, "map_name": pl.String})
    maps = pl.DataFrame(MP, schema={
        "map_id": pl.Int64, "match_id": pl.Int64, "map_number": pl.Int8, "map_name": pl.String,
        "team1_id": pl.Int64, "team2_id": pl.Int64, "team1_score": pl.Int16, "team2_score": pl.Int16,
        "team1_start_side": pl.String, "winner_id": pl.Int64, "date": pl.Datetime("us", "UTC"),
        **{k: pl.Int16 for k in HALF_COLS}})
    players = pl.DataFrame(PL, schema={
        "map_id": pl.Int64, "player_id": pl.Int64, "player_name": pl.String, "team_id": pl.Int64,
        "kills": pl.Int16, "deaths": pl.Int16, "assists": pl.Int16, "adr": pl.Float32, "kast": pl.Float32,
        "rating": pl.Float32, "rating_version": pl.String})
    rounds = pl.DataFrame(schema={
        "map_id": pl.Int64, "round_num": pl.Int16, "team1_side": pl.String, "winner_id": pl.Int64,
        "winner_side": pl.String, "end_reason": pl.String, "team1_equip": pl.Int32, "team2_equip": pl.Int32,
        "team1_buy_hltv": pl.String, "team2_buy_hltv": pl.String})
    return dict(matches=matches, vetoes=vetoes, maps=maps, rounds=rounds, player_map_stats=players)


def write_outputs(start: datetime, end: datetime) -> None:
    T = build_tables(start, end)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for k, df in T.items():
        df.write_parquet(PROCESSED / f"{k}.parquet")
        log.info("wrote %s: %d rows", k, df.height)
    m = T["matches"]
    if m.height:
        ev = (m.group_by("event_id").agg(pl.col("event_name").first().alias("name"), pl.len().alias("n_matches"),
                                         pl.col("stars").max().alias("max_stars"), pl.col("stars").mean().alias("mean_stars"),
                                         pl.col("date").min().alias("first_date"), pl.col("date").max().alias("last_date"))
              .sort("n_matches", descending=True))
        ev.write_csv(INTERIM / "events.csv")
        log.info("events.csv: %d events", ev.height)
    # sanity
    mp, pls = T["maps"], T["player_map_stats"]
    if mp.height:
        bad = pls.filter((pl.col("kast") < 0) | (pl.col("kast") > 1)).height
        cnt = pls.group_by("map_id").len().filter(pl.col("len") != 10).height
        log.info("sanity: maps=%d maps_without_10_players=%d kast_out_of_range=%d", mp.height, cnt, bad)


# ------------------------------------------------------------------ main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-09-07")
    ap.add_argument("--end", default="2026-12-07")
    ap.add_argument("--warmup-start", default="2026-06-01")
    ap.add_argument("--stars", type=int, default=1)
    ap.add_argument("--limit", type=int, default=None, help="max NEW match pages to fetch (testing)")
    ap.add_argument("--build-only", action="store_true", help="skip network, only rebuild tables from checkpoint")
    ap.add_argument("--reparse", action="store_true",
                    help="re-parse all checkpointed matches from the HTML cache (no network), then rebuild tables")
    ap.add_argument("--log", default=str(INTERIM / "collect.log"))
    a = ap.parse_args(argv)

    INTERIM.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler(a.log, encoding="utf-8"), logging.StreamHandler(sys.stdout)])
    start, end, wstart = _day(a.start), _day(a.end), _day(a.warmup_start)
    if a.reparse:
        reparse_from_cache(HLTVClient())
        write_outputs(start, end)
        return 0
    if a.build_only:
        write_outputs(start, end)
        return 0

    client = HLTVClient()
    rows = list_results(client, f"stars={a.stars}", stop_before=wstart)
    uniq = {r["match_id"]: r for r in rows}
    in_scope = {k: r for k, r in uniq.items() if start <= r["date_utc"] < end + timedelta(days=1)}
    warm = [r for r in uniq.values() if wstart <= r["date_utc"] < start]
    log.info("listing: %d unique; in scope %d; warmup %d", len(uniq), len(in_scope), len(warm))

    if warm:
        pl.DataFrame([{k: r[k] for k in ("match_id", "date_utc", "team1", "team2", "score1", "score2",
                                         "event_name", "stars", "format")} for r in warm]).rename(
            {"date_utc": "date"}).write_parquet(INTERIM / "warmup_results.parquet")

    # all Major matches regardless of stars
    for eid in sorted(discover_major_event_ids(client, list(in_scope.values()))):
        extra = list_results(client, f"event={eid}")
        for r in extra:
            r["event_name"] = r["event_name"] or f"event:{eid}"
            if r["match_id"] not in in_scope and start <= r["date_utc"] < end + timedelta(days=1):
                in_scope[r["match_id"]] = r
        log.info("event %s: %d results listed", eid, len(extra))
    log.info("total in scope after Major extras: %d", len(in_scope))

    done = load_checkpoint()
    todo = [r for r in sorted(in_scope.values(), key=lambda r: r["date_utc"]) if r["match_id"] not in done]
    log.info("to fetch: %d (already parsed: %d)", len(todo), len(done))
    n = 0
    for i, r in enumerate(todo, 1):
        if a.limit is not None and n >= a.limit:
            break
        try:
            rec = fetch_match(client, r)
        except CloudflareBlocked:
            log.error("persistent Cloudflare block, stopping; re-run to resume")
            break
        except Exception as e:  # noqa: BLE001
            log.error("match %s failed: %s", r["match_id"], e)
            continue
        n += 1
        if rec:
            append_checkpoint(rec)
        if i % 10 == 0 or i == len(todo):
            log.info("progress %d/%d", i, len(todo))
    write_outputs(start, end)
    log.info("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
