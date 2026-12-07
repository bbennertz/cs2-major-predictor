"""Demo pipeline: one archive at a time (download -> extract -> parse -> parquet -> delete).

    PYTHONPATH=src python -m cs2pred.demos.run --stages playoffs,stage3,stage2,stage1 [--max-matches N]
    PYTHONPATH=src python -m cs2pred.demos.run --local-archive <file.rar|zip|dem> --match-id <id>

Resumable via data/interim/demos/manifest.csv. Per-match output parts live in data/interim/demos/parts/
and are concatenated into data/processed/demo_rounds.parquet / demo_player_stats.parquet after each match.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import polars as pl

from cs2pred.demos import transforms as T
from cs2pred.hltv.client import CloudflareBlocked, HLTVClient

ROOT = Path(__file__).resolve().parents[3]
RAW = ROOT / "data" / "raw" / "demos"
INTERIM = ROOT / "data" / "interim" / "demos"
PARTS = INTERIM / "parts"
PROCESSED = ROOT / "data" / "processed"
MANIFEST = INTERIM / "manifest.csv"
FIELDS = ["match_id", "status", "maps_parsed", "bytes", "error", "started_at", "finished_at"]
SEVENZ = Path("C:/Program Files/7-Zip/7z.exe")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_manifest() -> dict[int, dict]:
    if not MANIFEST.exists():
        return {}
    with open(MANIFEST, newline="", encoding="utf-8") as f:
        return {int(r["match_id"]): r for r in csv.DictReader(f)}


def write_manifest(rows: dict[int, dict]) -> None:
    INTERIM.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows.values():
            w.writerow({k: r.get(k, "") for k in FIELDS})
    tmp.replace(MANIFEST)


def extract(archive: Path, dest: Path) -> list[Path]:
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix.lower() == ".dem":
        shutil.copy2(archive, dest / archive.name)
    elif SEVENZ.exists():
        subprocess.run([str(SEVENZ), "x", "-y", f"-o{dest}", str(archive)], check=True, capture_output=True)
    else:  # Windows bsdtar reads rar/zip
        subprocess.run(["tar", "-xf", str(archive), "-C", str(dest)], check=True, capture_output=True)
    return sorted(dest.rglob("*.dem"))


def parse_dem(dem: Path, match_id: int) -> tuple[str, pl.DataFrame, pl.DataFrame]:
    from awpy import Demo

    d = Demo(dem)
    map_name = str(d.header["map_name"]).removeprefix("de_").lower()
    d.load("rounds", "round_economy", "stats", "players")
    rounds = T.valid_rounds(d.rounds)
    players = d.players
    props_start = d.snapshots(ticks=rounds["start_tick"].to_list())
    props_freeze = d.snapshots(ticks=rounds["freeze_end_tick"].to_list())
    out = T.build_demo_rounds(d.rounds, d.round_economy, props_start, props_freeze, players, match_id, map_name)
    stats = T.build_player_stats(d.stats, players, match_id, map_name)
    return map_name, out, stats


def concat_outputs() -> None:
    PROCESSED.mkdir(parents=True, exist_ok=True)
    for kind, out in (("rounds", "demo_rounds.parquet"), ("stats", "demo_player_stats.parquet")):
        files = sorted(PARTS.glob(f"{kind}_*.parquet"))
        if files:
            pl.concat([pl.read_parquet(f) for f in files]).write_parquet(PROCESSED / out)


def process_archive(archive: Path, match_id: int, hltv_maps: list[tuple[str, int, int]] | None) -> tuple[int, list[str]]:
    work = RAW / f"extract_{match_id}"
    shutil.rmtree(work, ignore_errors=True)
    warnings: list[str] = []
    n = 0
    try:
        dems = extract(archive, work)
        if not dems:
            raise RuntimeError("no .dem in archive")
        for dem in dems:
            map_name, rounds, stats = parse_dem(dem, match_id)
            expect = None
            if hltv_maps:
                sums = [a + b for m, a, b in hltv_maps if m == map_name]
                expect = sums[0] if len(sums) == 1 else None
            for p in T.validate_rounds(rounds, expect):
                warnings.append(f"{map_name}: {p}")
            PARTS.mkdir(parents=True, exist_ok=True)
            rounds.write_parquet(PARTS / f"rounds_{match_id}_{map_name}.parquet")
            stats.write_parquet(PARTS / f"stats_{match_id}_{map_name}.parquet")
            dem.unlink(missing_ok=True)
            n += 1
    finally:
        shutil.rmtree(work, ignore_errors=True)
        archive.unlink(missing_ok=True)
    return n, warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="playoffs,stage3,stage2,stage1")
    ap.add_argument("--max-matches", type=int, default=None)
    ap.add_argument("--retry-failed", action="store_true", default=True)
    ap.add_argument("--local-archive", type=Path, help="process a manually downloaded archive/.dem")
    ap.add_argument("--match-id", type=int)
    a = ap.parse_args(argv)
    manifest = read_manifest()

    if a.local_archive:
        t0 = time.time()
        n, w = process_archive(a.local_archive, a.match_id, None)
        manifest[a.match_id] = dict(match_id=a.match_id, status="done", maps_parsed=n, bytes=0,
                                    error="; ".join(w), started_at=now(), finished_at=now())
        write_manifest(manifest)
        concat_outputs()
        print(f"{a.match_id}: {n} maps in {time.time()-t0:.0f}s warnings={w}")
        return 0

    from cs2pred.demos.source import discover

    client = HLTVClient()
    matches = discover(client, set(a.stages.split(",")))
    todo = [m for m in matches if manifest.get(m.match_id, {}).get("status") != "done"]
    print(f"{len(matches)} matches, {len(todo)} to do", flush=True)
    done = 0
    for m in todo:
        if a.max_matches is not None and done >= a.max_matches:
            break
        row = dict(match_id=m.match_id, status="running", maps_parsed=0, bytes=0, error="", started_at=now())
        manifest[m.match_id] = row
        write_manifest(manifest)
        t0 = time.time()
        archive = RAW / f"{m.match_id}.rar"
        try:
            if m.demo_id is None:
                row.update(status="no_demo", error="no demo link on match page")
                continue
            client.download(f"https://www.hltv.org/download/demo/{m.demo_id}", archive)
            row["bytes"] = archive.stat().st_size
            n, warns = process_archive(archive, m.match_id, m.maps)
            row.update(status="done", maps_parsed=n, error="; ".join(warns))
            concat_outputs()
            print(f"{m.match_id} {m.stage} {m.team1}-{m.team2}: {n} maps, {row['bytes']/1e6:.0f} MB, "
                  f"{time.time()-t0:.0f}s {warns}", flush=True)
            done += 1
        except CloudflareBlocked as e:
            row.update(status="blocked", error=str(e))
            print(f"{m.match_id}: BLOCKED by Cloudflare; aborting run", flush=True)
            row["finished_at"] = now()
            write_manifest(manifest)
            return 2
        except Exception as e:  # keep going; retried next run
            row.update(status="failed", error=f"{type(e).__name__}: {e}"[:300])
            print(f"{m.match_id}: FAILED {e}\n{traceback.format_exc()}", flush=True)
            archive.unlink(missing_ok=True)
        finally:
            row["finished_at"] = now()
            write_manifest(manifest)
    return 0


if __name__ == "__main__":
    sys.exit(main())
