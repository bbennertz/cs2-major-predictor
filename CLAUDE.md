# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Portfolio data-science project: predicts the **PGL Major Singapore 2026** CS2 playoffs (QF Dec 10–11 Bo3, SF Dec 12 Bo3, 3rd-place + Bo5 final Dec 13) and serves the results in a Streamlit "hub". Public repo, MIT. The user writes in Portuguese; UI text and notebook prose are in Portuguese, code/comments in English.

## Commands

Windows machine; the venv is `.venv` (Python 3.12). There is no `uv`.

```bash
.venv/Scripts/python -m pytest                      # all tests (pythonpath=src via pyproject)
.venv/Scripts/python -m pytest tests/dp -q          # one area
.venv/Scripts/python -m pytest tests/dp/test_map_dp.py::test_name   # single test
.venv/Scripts/streamlit run app/Home.py             # the hub
```

The package is not pip-installed. Tests get `src/` on the path from `[tool.pytest.ini_options] pythonpath`; scripts must run from the repo root with `src` on `PYTHONPATH`, or install it editable first.

## Architecture: a chain of models, each a DP over the one below

1. **P(round)** (`src/cs2pred/model/`): pre-round win probability from a global model (LightGBM, with logistic regression as the baseline) trained on ~3 months of tier-S matches. Features are **rolling, computed only from matches before the one being predicted**: player Rating 3.0/KAST, team round-win rates and CT-side rates per map (shrunk), Elo per map, buy categories, loss bonus, score context. A test must fail if any feature uses data from the match itself.
2. **P(map)** (`src/cs2pred/dp/map_dp.py`): exact backward induction over (score, side, buy category per team, loss-bonus level). Next-round buys come from an empirical transition tensor `T[cur, won, lb, next]`. Overtime (MR3 blocks that repeat) is solved in closed form.
3. **P(series)** (`dp/series_dp.py`): maps are independent given P(map); averaged over a **probabilistic veto distribution** learned from each team's pick/ban history. The real veto replaces it once known.
4. **P(title)** (`dp/bracket_dp.py`): exact propagation through the 8-team bracket (no Monte Carlo except in tests). Supports already-decided results for live updates.

Buy categories (`src/cs2pred/economy/`) are picked empirically: HLTV bands vs KDE valleys vs GMM, chosen by round-model log-loss, K ≤ 5. Production categorizers must work from **equipment value alone**, because HLTV pages have no money balance; the 2D view (spend × money left) exists only in demo data.

**`CONTRACTS.md` is the source of truth** for every parquet schema and module interface. Read it before touching data flow, and update it when an interface changes.

## Data sources and constraints

- **HLTV pages** (`src/cs2pred/hltv/`): matches, vetoes, per-round economy, per-map player stats. Always go through `HLTVClient` (curl_cffi Chrome impersonation, ≥2.5 s between requests, disk cache in `data/raw/html/`, raises `CloudflareBlocked`). Never commit raw HTML; only aggregated tables.
- **Demos: dropped** (decision 2026-12-07). HLTV's demo CDN (`r2-demos.hltv.org`) serves a Cloudflare challenge to scripts, and the user chose not to download through the browser. `src/cs2pred/demos/` (awpy pipeline, `--local-archive` CLI) stays in the repo, unused. Do not try to get around the challenge.
- `sneakyzero/cs2-pro-round-economy` (HF, Mar–Apr 2026) supplies the **2D spend × money-left charts** (it has team balances) and was the testbed for buy categories. It is never part of final model training. The CounterQuant HF datasets are private/unavailable.
- `data/` is gitignored. `data/predictions/` is **append-only**: timestamped snapshots written *before* each playoff match are the basis of the honest end-of-Major evaluation. Never overwrite or backfill them.

## Deadline priorities

Predictions must be frozen before the first quarterfinal on 2026-12-10. If time is short, cut in this order: buy-category comparison → veto model → player features → hub pages other than Chaveamento. Never cut the DP chain or the timestamped predictions.
