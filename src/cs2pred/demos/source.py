"""HLTV-side discovery for the Singapore Major: match lists, stage, maps, demo link. Page HTML is untrusted."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from cs2pred.hltv.client import HLTVClient

# event id -> default stage label (8302 = main event: Stage 3 + playoffs, split by date)
EVENTS = {9303: "stage1", 9304: "stage2", 8302: "stage3"}
PLAYOFF_START = datetime(2026, 12, 10, tzinfo=timezone.utc)
SLUG_KEY = "pgl-major-singapore-2026"
PRIORITY = {"playoffs": 0, "stage3": 1, "stage2": 2, "stage1": 3}


@dataclass
class MatchInfo:
    match_id: int
    path: str
    stage: str
    date: datetime | None = None
    team1: str = ""
    team2: str = ""
    demo_id: int | None = None
    maps: list[tuple[str, int, int]] = field(default_factory=list)  # (map_name, score1, score2)


def list_event_matches(client: HLTVClient, event_id: int) -> list[tuple[int, str]]:
    html = client.get(f"/results?event={event_id}")
    out: dict[int, str] = {}
    for m in re.finditer(r'href="(/matches/(\d+)/([a-z0-9-]+))"', html):
        if SLUG_KEY in m.group(3):  # results pages also list unrelated sidebar matches
            out.setdefault(int(m.group(2)), m.group(1))
    return list(out.items())


def parse_match_page(html: str, match_id: int, path: str, event_stage: str) -> MatchInfo:
    mi = MatchInfo(match_id=match_id, path=path, stage=event_stage)
    m = re.search(r'class="timeAndEvent"><div class="time"[^>]*data-unix="(\d+)"', html)
    if m:
        mi.date = datetime.fromtimestamp(int(m.group(1)) / 1000, tz=timezone.utc)
    names = re.findall(r'<div class="teamName">([^<]+)</div>', html)
    if len(names) >= 2:
        mi.team1, mi.team2 = names[0].strip(), names[1].strip()
    d = re.search(r'data-demo-link="/download/demo/(\d+)"', html) or re.search(r'href="/download/demo/(\d+)"', html)
    if d:
        mi.demo_id = int(d.group(1))
    for mm in re.finditer(
        r'<div class="mapname">([^<]+)</div>.*?results-team-score">(\d+|-)<.*?results-team-score">(\d+|-)<',
        html, flags=re.S,
    ):
        name, a, b = mm.group(1).strip().lower(), mm.group(2), mm.group(3)
        if a.isdigit() and b.isdigit() and name not in ("tba", "default"):
            mi.maps.append((name, int(a), int(b)))
    if event_stage == "stage3" and mi.date and mi.date >= PLAYOFF_START:
        mi.stage = "playoffs"
    return mi


def discover(client: HLTVClient, stages: set[str]) -> list[MatchInfo]:
    """Matches of the requested stages, sorted by priority then newest first."""
    out: list[MatchInfo] = []
    for event_id, stage in EVENTS.items():
        if stage not in stages and not (stage == "stage3" and "playoffs" in stages):
            continue
        for mid, path in list_event_matches(client, event_id):
            html = client.get(path)
            mi = parse_match_page(html, mid, path, stage)
            if mi.stage in stages and mi.maps:
                out.append(mi)
    out.sort(key=lambda x: (PRIORITY[x.stage], -(x.date.timestamp() if x.date else 0)))
    return out
