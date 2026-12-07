"""Exact single-elimination bracket probabilities (8 teams, third-place match).

The bracket is data-driven: an ordered list of matches, each with an ``id``, a ``stage``
(``qf`` / ``sf`` / ``final`` / ``third``), two slot sources ``a`` and ``b`` and a ``best_of``.
A source is either a team (any hashable, e.g. an HLTV id or a name) or a reference
``"W:<match id>"`` / ``"L:<match id>"`` to the winner / loser of an earlier match.

Algorithm: every slot holds a probability distribution over teams.  For a match with slot
distributions ``da`` and ``db`` (independent, because they come from disjoint subtrees)::

    P(t wins) = da[t] * sum_u db[u] * p_series(t, u)        for t in slot a (and symmetrically)

Winner and loser distributions feed later matches; no sampling is involved.  Already
played matches are supplied as ``results={match_id: winning_team}``; the winner then has
probability 1 of advancing and the loser distribution is the (normalised) opposing slot.

Output columns: ``team, p_sf, p_final, p_champion, p_third`` where ``p_sf`` is the
probability of playing in a ``sf`` match, ``p_final`` in the ``final``, ``p_champion`` of
winning it and ``p_third`` of winning the ``third`` match.

Example ``config/bracket.yaml`` (owned by someone else; shown for the format)::

    best_of: {qf: 3, sf: 3, final: 5, third: 3}   # defaults, optional
    matches:
      - {id: QF1, stage: qf,    a: 4608,  b: 6667,  best_of: 3}
      - {id: QF2, stage: qf,    a: 9565,  b: 4494}
      - {id: QF3, stage: qf,    a: 5995,  b: 7020}
      - {id: QF4, stage: qf,    a: 6665,  b: 4991}
      - {id: SF1, stage: sf,    a: "W:QF1", b: "W:QF2"}
      - {id: SF2, stage: sf,    a: "W:QF3", b: "W:QF4"}
      - {id: F,   stage: final, a: "W:SF1", b: "W:SF2"}
      - {id: P3,  stage: third, a: "L:SF1", b: "L:SF2"}
    results:            # optional, already played
      QF1: 4608

A shorter form ``{qf_pairs: [[A, B], [C, D], [E, F], [G, H]]}`` (plus optional ``best_of``
and ``results``) builds the standard bracket via :func:`standard_bracket`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Hashable, Mapping, Sequence

import numpy as np
import pandas as pd

__all__ = [
    "MatchSpec",
    "BracketConfig",
    "DEFAULT_BEST_OF",
    "standard_bracket",
    "bracket_config_from_dict",
    "load_bracket_yaml",
    "bracket_probs",
    "simulate_bracket",
]

DEFAULT_BEST_OF = {"qf": 3, "sf": 3, "final": 5, "third": 3}
STAGES = ("qf", "sf", "final", "third")

PSeries = Callable[[Any, Any, int], float]


@dataclass(frozen=True)
class MatchSpec:
    id: str
    stage: str
    a: Any
    b: Any
    best_of: int


@dataclass
class BracketConfig:
    matches: list[MatchSpec]
    results: dict[str, Any] = field(default_factory=dict)

    def teams(self) -> list[Any]:
        ids = {m.id for m in self.matches}
        out: list[Any] = []
        for m in self.matches:
            for s in (m.a, m.b):
                if _ref(s, ids) is None and s not in out:
                    out.append(s)
        return out


def _ref(src: Any, ids: set[str]) -> tuple[str, str] | None:
    """Parse ``"W:QF1"`` / ``"L:QF1"``; ``None`` if ``src`` is a literal team."""
    if isinstance(src, str) and len(src) > 2 and src[1] == ":" and src[0] in "WL" and src[2:] in ids:
        return src[0], src[2:]
    return None


def standard_bracket(
    qf_pairs: Sequence[tuple[Any, Any]],
    best_of: Mapping[str, int] | None = None,
    results: Mapping[str, Any] | None = None,
) -> BracketConfig:
    """QF1..QF4 -> SF1 (W QF1 v W QF2), SF2 (W QF3 v W QF4) -> final + third-place match."""
    if len(qf_pairs) != 4:
        raise ValueError("need exactly 4 quarterfinal pairs")
    bo = {**DEFAULT_BEST_OF, **(best_of or {})}
    ms = [MatchSpec(f"QF{i + 1}", "qf", a, b, bo["qf"]) for i, (a, b) in enumerate(qf_pairs)]
    ms += [
        MatchSpec("SF1", "sf", "W:QF1", "W:QF2", bo["sf"]),
        MatchSpec("SF2", "sf", "W:QF3", "W:QF4", bo["sf"]),
        MatchSpec("F", "final", "W:SF1", "W:SF2", bo["final"]),
        MatchSpec("P3", "third", "L:SF1", "L:SF2", bo["third"]),
    ]
    return BracketConfig(ms, dict(results or {}))


def bracket_config_from_dict(d: Mapping[str, Any]) -> BracketConfig:
    """Build a :class:`BracketConfig` from a parsed YAML/JSON dict (see module docstring)."""
    if "stages" in d:
        return _from_contract_stages(d)
    results = dict(d.get("results") or {})
    bo = {**DEFAULT_BEST_OF, **(d.get("best_of") or {})}
    if "matches" not in d:
        return standard_bracket([tuple(p) for p in d["qf_pairs"]], bo, results)
    ms = []
    for m in d["matches"]:
        ms.append(MatchSpec(str(m["id"]), m["stage"], m["a"], m["b"], int(m.get("best_of", bo[m["stage"]]))))
    cfg = BracketConfig(ms, results)
    _validate(cfg)
    return cfg


def _from_contract_stages(d: Mapping[str, Any]) -> BracketConfig:
    """Adapter for the canonical config/bracket.yaml format (see CONTRACTS.md).

    Teams are identified by HLTV team id. ``results`` maps slot ids (QF1, SF2, FINAL, THIRD)
    to the winning team id.
    """
    st = d["stages"]
    qf = st["quarterfinals"]
    ms: list[MatchSpec] = []
    for m in qf["matches"]:
        ms.append(MatchSpec(str(m["slot"]), "qf", int(m["team1"]["id"]), int(m["team2"]["id"]), int(qf.get("best_of", 3))))
    sf = st["semifinals"]
    for m in sf["matches"]:
        a, b = m["from"]
        ms.append(MatchSpec(str(m["slot"]), "sf", f"W:{a}", f"W:{b}", int(sf.get("best_of", 3))))
    fa, fb = st["final"]["from"]
    ms.append(MatchSpec("FINAL", "final", f"W:{fa}", f"W:{fb}", int(st["final"].get("best_of", 5))))
    if "third_place" in st:
        ta, tb = st["third_place"]["from"]
        ms.append(MatchSpec("THIRD", "third", f"L:{ta}", f"L:{tb}", int(st["third_place"].get("best_of", 3))))
    results = {str(k): int(v) for k, v in (d.get("results") or {}).items()}
    cfg = BracketConfig(ms, results)
    _validate(cfg)
    return cfg


def load_bracket_yaml(path: str | Path) -> BracketConfig:
    """Load a bracket config from a YAML file (requires PyYAML)."""
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        return bracket_config_from_dict(yaml.safe_load(fh))


def _validate(cfg: BracketConfig) -> None:
    seen: set[str] = set()
    ids = {m.id for m in cfg.matches}
    if len(ids) != len(cfg.matches):
        raise ValueError("duplicate match ids")
    for m in cfg.matches:
        if m.stage not in STAGES:
            raise ValueError(f"unknown stage {m.stage!r}")
        for s in (m.a, m.b):
            r = _ref(s, ids)
            if r and r[1] not in seen:
                raise ValueError(f"{m.id}: source {s} must refer to an earlier match")
        seen.add(m.id)
    for mid in cfg.results:
        if mid not in ids:
            raise ValueError(f"result for unknown match {mid}")


def bracket_probs(
    teams: Sequence[Any] | None,
    qf_pairs: Sequence[tuple[Any, Any]] | None,
    p_series: PSeries,
    *,
    best_of: Mapping[str, int] | None = None,
    results: Mapping[str, Any] | None = None,
    config: BracketConfig | None = None,
) -> pd.DataFrame:
    """Exact stage-reach probabilities.

    Either ``qf_pairs`` (standard bracket) or a full ``config`` is used; ``teams`` fixes the
    row order (defaults to the teams in the bracket).  ``p_series(a, b, best_of)`` is
    P(a beats b).  ``results`` maps match id -> winning team for matches already played.
    """
    cfg = config or standard_bracket(qf_pairs or [], best_of, results)
    if config is not None and results:
        cfg = BracketConfig(config.matches, {**config.results, **results})
    _validate(cfg)
    ids = {m.id for m in cfg.matches}
    cache: dict[tuple[Any, Any, int], float] = {}

    def ps(a: Any, b: Any, bo: int) -> float:
        key = (a, b, bo)
        if key not in cache:
            cache[key] = float(p_series(a, b, bo))
        return cache[key]

    win: dict[str, dict[Any, float]] = {}
    lose: dict[str, dict[Any, float]] = {}
    reach = {s: {} for s in STAGES}
    champion: dict[Any, float] = {}
    third: dict[Any, float] = {}

    def slot(src: Any) -> dict[Any, float]:
        r = _ref(src, ids)
        if r is None:
            return {src: 1.0}
        return win[r[1]] if r[0] == "W" else lose[r[1]]

    for m in cfg.matches:
        da, db = dict(slot(m.a)), dict(slot(m.b))
        if m.id in cfg.results:
            w = cfg.results[m.id]
            if w in da and da[w] > 0:
                keep, other = da, db
            elif w in db and db[w] > 0:
                keep, other = db, da
            else:
                raise ValueError(f"fixed winner {w!r} of {m.id} cannot be in the match")
            tot = sum(other.values())
            other = {t: v / tot for t, v in other.items()}
            keep = {w: 1.0}
            da, db = (keep, other) if w in da else (other, keep)
            W = {w: 1.0}
            L = dict(other)
        else:
            W, L = {}, {}
            for t, pt in da.items():
                s = sum(pu * ps(t, u, m.best_of) for u, pu in db.items())
                W[t] = W.get(t, 0.0) + pt * s
                L[t] = L.get(t, 0.0) + pt * (sum(db.values()) - s)
            for u, pu in db.items():
                s = sum(pt * ps(u, t, m.best_of) for t, pt in da.items())
                W[u] = W.get(u, 0.0) + pu * s
                L[u] = L.get(u, 0.0) + pu * (sum(da.values()) - s)
        win[m.id], lose[m.id] = W, L
        for d in (da, db):
            for t, v in d.items():
                reach[m.stage][t] = reach[m.stage].get(t, 0.0) + v
        if m.stage == "final":
            for t, v in W.items():
                champion[t] = champion.get(t, 0.0) + v
        if m.stage == "third":
            for t, v in W.items():
                third[t] = third.get(t, 0.0) + v

    order = list(teams) if teams is not None else cfg.teams()
    return pd.DataFrame(
        {
            "team": order,
            "p_sf": [reach["sf"].get(t, 0.0) for t in order],
            "p_final": [reach["final"].get(t, 0.0) for t in order],
            "p_champion": [champion.get(t, 0.0) for t in order],
            "p_third": [third.get(t, 0.0) for t in order],
        }
    )


def simulate_bracket(
    config: BracketConfig,
    p_series: PSeries,
    n: int = 100_000,
    seed: int = 0,
    teams: Sequence[Any] | None = None,
) -> pd.DataFrame:
    """Monte Carlo cross-check of :func:`bracket_probs` (same output columns). Test use only."""
    rng = np.random.default_rng(seed)
    order = list(teams) if teams is not None else config.teams()
    index = {t: i for i, t in enumerate(order)}
    N = len(order)
    pm: dict[int, np.ndarray] = {}
    for m in config.matches:
        if m.best_of not in pm:
            pm[m.best_of] = np.array(
                [[0.5 if i == j else p_series(order[i], order[j], m.best_of) for j in range(N)] for i in range(N)]
            )
    ids = {m.id for m in config.matches}
    win: dict[str, np.ndarray] = {}
    lose: dict[str, np.ndarray] = {}
    counts = {k: np.zeros(N) for k in ("p_sf", "p_final", "p_champion", "p_third")}

    def slot(src: Any) -> np.ndarray:
        r = _ref(src, ids)
        if r is None:
            return np.full(n, index[src])
        return (win if r[0] == "W" else lose)[r[1]]

    for m in config.matches:
        a, b = slot(m.a), slot(m.b)
        if m.id in config.results:
            w = np.full(n, index[config.results[m.id]])
            if not np.all((a == w) | (b == w)):
                raise ValueError("fixed winner not always in the match (provide upstream results)")
        else:
            w = np.where(rng.random(n) < pm[m.best_of][a, b], a, b)
        l = np.where(w == a, b, a)
        win[m.id], lose[m.id] = w, l
        if m.stage == "sf":
            counts["p_sf"] += np.bincount(a, minlength=N) + np.bincount(b, minlength=N)
        if m.stage == "final":
            counts["p_final"] += np.bincount(a, minlength=N) + np.bincount(b, minlength=N)
            counts["p_champion"] += np.bincount(w, minlength=N)
        if m.stage == "third":
            counts["p_third"] += np.bincount(w, minlength=N)
    df = pd.DataFrame({"team": order, **{k: v / n for k, v in counts.items()}})
    return df
