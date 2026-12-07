"""HTML parsers for HLTV pages (selectolax/lexbor). One function per page type.

All functions take raw HTML and return plain dicts/lists. HTML is treated as untrusted data.

Page types implemented:
- parse_results(html)        /results?...            (listing, 100 per page)
- parse_match(html)          /matches/<id>/<slug>    (veto, maps, per-map player stats, demo link)
- parse_event_bracket(html)  /events/<id>/<slug>     (playoff bracket JSON embedded in page)

NOT implemented: /stats/matches/mapstatsid/... (round history) and the economy page. Cloudflare serves
a challenge for /stats/* even through curl_cffi (see README note in collect.py), so there is no HTML to
build a parser against. Per-map player stats come from the match page instead (Rating 3.0, K-D, ADR, KAST;
no assists there).
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from selectolax.lexbor import LexborHTMLParser

BASE = "https://www.hltv.org"

_VETO_RE = re.compile(
    r"^\s*(\d+)\.\s+(?:(?P<team>.+?)\s+(?P<act>removed|picked)\s+(?P<map1>\S+)|(?P<map2>\S+)\s+was left over)\s*$"
)


def _utc(ms: str | int | float | None) -> datetime | None:
    if ms in (None, ""):
        return None
    return datetime.fromtimestamp(int(float(ms)) / 1000, tz=timezone.utc)


def _txt(node) -> str:
    return node.text(strip=True) if node is not None else ""


def _id_from(href: str, kind: str) -> int | None:
    m = re.search(rf"/{kind}/(\d+)", href or "")
    return int(m.group(1)) if m else None


def _map_name(s: str) -> str:
    s = s.strip().lower()
    return s[3:] if s.startswith("de_") else s


# --------------------------------------------------------------------------- results listing
def parse_results(html: str) -> dict:
    """Return {'total': int|None, 'offset': int|None, 'results': [...]}.

    Each result: match_id, url, team1, team2, score1, score2, event_name (None on event-filtered pages),
    stars (0-5), format ('bo3' / 'bo1' / ... as shown), date_utc (datetime of the result entry).
    The 'Featured results' block (big-results) duplicates rows and is ignored.
    """
    t = LexborHTMLParser(html)
    total = offset = None
    pg = t.css_first(".pagination-data")
    if pg:
        m = re.match(r"\s*(\d+)\s*-\s*(\d+)\s+of\s+(\d+)", pg.text())
        if m:
            offset, total = int(m.group(1)) - 1, int(m.group(3))
    out = []
    for rc in t.css("div.results-all div.result-con"):
        a = rc.css_first("a")
        if a is None:
            continue
        href = a.attributes.get("href", "")
        mid = _id_from(href, "matches")
        if mid is None:
            continue
        # skip rows inside the featured block
        par, featured = rc.parent, False
        while par is not None:
            if "big-results" in (par.attributes.get("class") or ""):
                featured = True
                break
            par = par.parent
        if featured:
            continue
        sc = rc.css_first(".result-score")
        s1 = s2 = None
        if sc is not None:
            m = re.match(r"\s*(\d+)\s*-\s*(\d+)", sc.text())
            if m:
                s1, s2 = int(m.group(1)), int(m.group(2))
        ev = rc.css_first(".event-name")
        fmt = rc.css_first(".map-text")
        out.append(
            {
                "match_id": mid,
                "url": href,
                "team1": _txt(rc.css_first(".team1 .team")),
                "team2": _txt(rc.css_first(".team2 .team")),
                "score1": s1,
                "score2": s2,
                "event_name": _txt(ev) if ev else None,
                "stars": len(rc.css(".stars .star")),
                "format": _txt(fmt) if fmt else None,
                "date_utc": _utc(rc.attributes.get("data-zonedgrouping-entry-unix")),
            }
        )
    return {"total": total, "offset": offset, "results": out}


# --------------------------------------------------------------------------- match page
def _parse_stat_row(tr) -> dict | None:
    a = tr.css_first("td.players a")
    if a is None:
        return None
    pid = _id_from(a.attributes.get("href", ""), "player")
    nick = tr.css_first(".player-nick")
    kd = _txt(tr.css_first("td.kd.traditional-data"))
    m = re.match(r"(\d+)\s*-\s*(\d+)", kd)
    adr = _txt(tr.css_first("td.adr.traditional-data"))
    kast = _txt(tr.css_first("td.kast.traditional-data")).rstrip("%")
    rating = _txt(tr.css_first("td.rating"))

    def f(x):
        try:
            return float(x)
        except ValueError:
            return None

    return {
        "player_id": pid,
        "player_name": _txt(nick) if nick else _txt(a),
        "kills": int(m.group(1)) if m else None,
        "deaths": int(m.group(2)) if m else None,
        "adr": f(adr),
        "kast": (f(kast) / 100.0) if f(kast) is not None else None,
        "rating": f(rating),
    }


def _parse_player_tables(t: LexborHTMLParser, map_ids: list[int]) -> dict[int, list[dict]]:
    res: dict[int, list[dict]] = {}
    for mid in map_ids:
        box = t.css_first(f'div.stats-content[id="{mid}-content"]')
        if box is None:
            continue
        rows: list[dict] = []
        for tb in box.css("table.totalstats"):  # team1 table first, team2 second
            hdr = tb.css_first("tr.header-row")
            tid = None
            ver = None
            if hdr is not None:
                ta = hdr.css_first("a.teamName")
                tid = _id_from(ta.attributes.get("href", ""), "team") if ta else None
                rd = hdr.css_first(".ratingDesc")
                ver = _txt(rd) if rd else None
            for tr in tb.css("tr"):
                if "header-row" in (tr.attributes.get("class") or ""):
                    continue
                r = _parse_stat_row(tr)
                if r:
                    r["team_id"] = tid
                    r["rating_version"] = ver
                    rows.append(r)
        res[mid] = rows
    return res


def parse_half_scores(spans: list[tuple[str, str]]) -> dict | None:
    """Parse the (class, text) span sequence of `.results-center-half-score`.

    Format: "(a:b; c:d) (e:f)" -- first parenthesis = regulation halves (team1 number first, class = the side
    team1/team2 played), later parentheses = overtime segments. Returns team{1,2}_{ct,t}_rounds (regulation)
    and team{1,2}_ot_rounds, or None if no regulation halves could be read.
    """
    groups: list[list[tuple[tuple[str, int], tuple[str, int]]]] = [[]]
    toks = [(c, x.strip()) for c, x in spans]
    i = 0
    while i < len(toks):
        c, x = toks[i]
        if x.isdigit() and i + 2 < len(toks) and toks[i + 1][1] == ":" and toks[i + 2][1].isdigit():
            groups[-1].append(((c, int(x)), (toks[i + 2][0], int(toks[i + 2][1]))))
            i += 3
            continue
        if x.endswith(")") and groups[-1]:
            groups.append([])
        i += 1
    groups = [g for g in groups if g]
    if not groups or len(groups[0]) != 2:
        return None
    r = {"team1_ct_rounds": 0, "team1_t_rounds": 0, "team2_ct_rounds": 0, "team2_t_rounds": 0}
    for (c1, n1), (c2, n2) in groups[0]:
        if c1 not in ("ct", "t") or c2 not in ("ct", "t") or c1 == c2:
            return None
        r[f"team1_{c1}_rounds"] += n1
        r[f"team2_{c2}_rounds"] += n2
    r["team1_ot_rounds"] = sum(a[1] for g in groups[1:] for a, _ in g)
    r["team2_ot_rounds"] = sum(b[1] for g in groups[1:] for _, b in g)
    return r


def parse_match(html: str) -> dict:
    """Parse a match page. Returns a dict; keys documented inline."""
    t = LexborHTMLParser(html)
    for sel in ("script", "style", "svg", "noscript"):
        for n in t.css(sel):
            n.decompose()
    box = t.css_first(".teamsBox")
    out: dict = {"ok": box is not None}
    if box is None:
        return out
    tl = [a for a in box.css("a") if "/team/" in a.attributes.get("href", "")]
    if len(tl) < 2:  # TBD teams (future bracket match)
        out["ok"] = False
        return out
    t1, t2 = tl[0], tl[1]
    out["team1_id"] = _id_from(t1.attributes["href"], "team")
    out["team2_id"] = _id_from(t2.attributes["href"], "team")
    out["team1_name"] = _txt(t1.css_first(".teamName"))
    out["team2_name"] = _txt(t2.css_first(".teamName"))
    ev = box.css_first(".event a")
    out["event_id"] = _id_from(ev.attributes.get("href", ""), "events") if ev else None
    out["event_name"] = _txt(ev) if ev else None
    tm = box.css_first(".time")
    out["date_utc"] = _utc(tm.attributes.get("data-unix")) if tm else None

    def score(cls):
        n = box.css_first(f".team{cls}-gradient > div:last-child")
        s = _txt(n)
        return int(s) if s.isdigit() else None

    out["team1_maps_won"], out["team2_maps_won"] = score(1), score(2)
    cd = box.css_first(".countdown")
    out["status"] = _txt(cd) if cd else None

    # info box: best_of + stage text
    info = None
    for n in t.css(".padding.preformatted-text"):
        if re.search(r"Best of \d", n.text()):
            info = n.text()
            break
    out["best_of"] = None
    out["stage"] = None
    if info:
        m = re.search(r"Best of (\d)", info)
        out["best_of"] = int(m.group(1)) if m else None
        extra = [ln.strip().lstrip("*").strip() for ln in info.splitlines()[1:] if ln.strip().lstrip("*").strip()]
        out["stage"] = extra[0][:200] if extra else None

    # demo
    d = t.css_first("[data-demo-link]")
    link = d.attributes.get("data-demo-link") if d else None
    out["demo_url"] = (BASE + link) if link and link.startswith("/") else link

    # veto
    names = {out["team1_name"]: out["team1_id"], out["team2_name"]: out["team2_id"]}
    vetoes = []
    for vb in t.css(".veto-box"):
        steps = []
        for d_ in vb.css(".padding > div"):
            m = _VETO_RE.match(d_.text())
            if not m:
                continue
            step = int(m.group(1))
            if m.group("team"):
                act = "ban" if m.group("act") == "removed" else "pick"
                steps.append(
                    {
                        "step": step,
                        "team_id": names.get(m.group("team").strip()),
                        "team_name": m.group("team").strip(),
                        "action": act,
                        "map_name": _map_name(m.group("map1")),
                    }
                )
            else:
                steps.append(
                    {"step": step, "team_id": None, "team_name": None, "action": "decider",
                     "map_name": _map_name(m.group("map2"))}
                )
        if steps:
            vetoes = steps
            break
    out["vetoes"] = vetoes

    # maps
    maps = []
    for mh in t.css(".mapholder"):
        res = mh.css_first(".results.played")
        if res is None:
            continue
        stats = mh.css_first("a.results-stats")
        msid = _id_from(stats.attributes.get("href", ""), "mapstatsid") if stats else None
        sc = [_txt(n) for n in res.css(".results-team-score")]
        if len(sc) != 2 or not all(s.isdigit() for s in sc):
            continue
        hs = res.css(".results-center-half-score span")
        first_side = None
        for s in hs:
            c = s.attributes.get("class") or ""
            if c in ("ct", "t"):
                first_side = c
                break
        half = parse_half_scores([((n.attributes.get("class") or "").strip(), n.text()) for n in hs])
        maps.append(
            {
                **(half or {}),
                "map_number": len(maps) + 1,
                "map_id": msid,
                "map_name": _map_name(_txt(mh.css_first(".mapname"))),
                "team1_score": int(sc[0]),
                "team2_score": int(sc[1]),
                "team1_start_side": first_side,
            }
        )
    out["maps"] = maps
    pls = _parse_player_tables(t, [m["map_id"] for m in maps if m["map_id"]])
    out["players"] = {str(k): v for k, v in pls.items()}
    return out


# --------------------------------------------------------------------------- event bracket
def parse_event_bracket(html: str) -> dict:
    """Return {'rounds': [{'name', 'slots': [{'slot','match_id','start_utc','best_of','team1','team2','from'}]}]}
    from the first embedded slotted-bracket JSON (the playoffs bracket)."""
    t = LexborHTMLParser(html)
    n = t.css_first("[data-slotted-bracket-json]")
    if n is None:
        return {"rounds": []}
    j = json.loads(n.attributes["data-slotted-bracket-json"])
    rounds = []
    for r in j.get("rounds", []):
        slots = []
        for k in sorted(k for k in r if k.startswith("slot")):
            s = r[k]
            mu = s["matchup"]
            m = mu["match"]

            def team(x):
                if x and x.get("type") == "known":
                    return {"id": x["id"]["teamId"], "name": x["name"]}
                return None

            frm = [e["slotId"]["id"] for e in (s.get("slotEntry1"), s.get("slotEntry2")) if e]
            slots.append(
                {
                    "slot": s["slotId"]["id"],
                    "match_id": m["matchId"],
                    "start_utc": _utc(m["startTime"]),
                    "best_of": m["numberOfMaps"],
                    "team1": team(mu.get("team1")),
                    "team2": team(mu.get("team2")),
                    "from": frm,
                }
            )
        rounds.append({"name": r["roundName"]["name"], "slots": slots})
    return {"bracket_name": j.get("name"), "rounds": rounds}
