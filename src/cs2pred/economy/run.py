"""End-to-end dev run: load testbed, compare categorisers, draw charts, save the chosen transition model.

    .venv/Scripts/python -m cs2pred.economy.run
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .categories import GMMCategories, HLTVBands, KDEValleys, QuantileBins, save_categorizer
from .evaluate import cv_evaluate, pick_winner, to_markdown
from .io import load_hf_team_rounds
from .plots import save_all
from .transitions import estimate_transitions, save_transitions

REPORTS = Path("data/reports/economy")
INTERIM = Path("data/interim/economy")


def fit_methods(d: pd.DataFrame, k: int = 4) -> dict:
    x = d[~d["is_pistol"]]
    return {
        "HLTV bands": HLTVBands(),
        f"KDE valleys (K={k})": KDEValleys(n_categories=k).fit(x["equip_value"]),
        f"GMM 1D (K={k})": GMMCategories(k, dim=1).fit(x["equip_value"]),
        f"Quantile (K={k})": QuantileBins(k).fit(x["equip_value"]),
    }


def build_chosen(d: pd.DataFrame, method: str, k: int):
    x = d[~d["is_pistol"]]
    if method.startswith("KDE valleys per side"):
        return KDEValleys(n_categories=k, per_side=True).fit(x["equip_value"], x["side"].to_numpy())
    if method.startswith("KDE"):
        return KDEValleys(n_categories=k).fit(x["equip_value"])
    if method.startswith("GMM 1D"):
        return GMMCategories(k, dim=1).fit(x["equip_value"])
    if method.startswith("Quantile"):
        return QuantileBins(k).fit(x["equip_value"])
    return HLTVBands()


def save_choice(d: pd.DataFrame, method: str, k: int):
    """Fit the chosen categorizer, save it and its transition tensors to data/interim/economy/."""
    cat = build_chosen(d, method, k)
    save_categorizer(cat, INTERIM / "chosen_categorizer.json")
    save_transitions(INTERIM / "transitions_pooled.npz", estimate_transitions(d, cat), cat)
    save_transitions(INTERIM / "transitions_by_side.npz", estimate_transitions(d, cat, per_side=True), cat)
    return cat


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Buy-category comparison and selection")
    ap.add_argument("--choose", help='skip CV and save this method, e.g. "KDE valleys"')
    ap.add_argument("--k", type=int, default=4)
    args = ap.parse_args()
    REPORTS.mkdir(parents=True, exist_ok=True)
    INTERIM.mkdir(parents=True, exist_ok=True)
    d = load_hf_team_rounds()
    if args.choose:
        cat = save_choice(d, args.choose, args.k)
        print("saved", args.choose, args.k, getattr(cat, "cuts", ""))
        return
    table = cv_evaluate(d)
    table.to_csv(REPORTS / "categoriser_comparison.csv", index=False)
    (REPORTS / "categoriser_comparison.md").write_text(to_markdown(table), encoding="utf-8")
    best, parsimonious = pick_winner(table)
    print(to_markdown(table))
    print("best:", best["method"], best["K_actual"], "| 1-SE:", parsimonious["method"], parsimonious["K_actual"])
    cat = build_chosen(d, best["method"], int(best["K_actual"]))
    save_categorizer(cat, INTERIM / "chosen_categorizer.json")
    T = estimate_transitions(d, cat)
    Ts = estimate_transitions(d, cat, per_side=True)
    save_transitions(INTERIM / "transitions_pooled.npz", T, cat)
    save_transitions(INTERIM / "transitions_by_side.npz", Ts, cat)
    cats = fit_methods(d, int(best["K_actual"]))
    cats[f"escolhido: {best['method']} (K={int(best['K_actual'])})"] = cat
    paths = save_all(d, cats, REPORTS, default=list(cats)[-1])
    print("\n".join(map(str, paths)))


if __name__ == "__main__":
    main()
