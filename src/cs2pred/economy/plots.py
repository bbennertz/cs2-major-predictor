"""Spending-dispersion charts: plotly (standalone HTML, interactive) and matplotlib (PNG) twins.

Charts (non-pistol rounds only, CT and T side by side, with the category boundaries of each method as
vertical lines - in plotly a dropdown toggles which method's boundaries are drawn):
  1. ``equip_vs_balance_density``   : density of equipment value (x) vs money left after buying (y)
  2. ``equip_vs_balance_winrate``   : same grid, coloured by round win rate per cell (cells with < min_count rounds blanked)
  3. ``equip_hist_kde_winrate``     : histogram + KDE of equipment value, win rate by equipment bin on a secondary axis
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .categories import _binned_kde

SIDE_LABEL = {"ct": "CT", "t": "T"}
METHOD_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#8c564b"]


def _cuts(cat, side: str) -> list[float]:
    sc = getattr(cat, "side_cuts", None)
    return list(sc[side]) if sc and side in sc else list(cat.cuts)


def _boundary_shapes(cats: dict, name: str | None, ncols: int = 2, sides=("ct", "t")) -> list[dict]:
    if name is None:
        return []
    shapes = []
    color = METHOD_COLORS[list(cats).index(name) % len(METHOD_COLORS)]
    for j, s in enumerate(sides):
        ax = "" if j == 0 else str(j + 1)
        for c in _cuts(cats[name], s):
            shapes.append(dict(type="line", xref=f"x{ax}", yref=f"y{ax} domain", x0=c, x1=c, y0=0, y1=1,
                               line=dict(color=color, width=2, dash="dash")))
    return shapes


def _method_menu(cats: dict, default: str | None) -> list[dict]:
    buttons = [dict(label="sem fronteiras", method="relayout", args=[{"shapes": []}])]
    for n in cats:
        buttons.append(dict(label=n, method="relayout", args=[{"shapes": _boundary_shapes(cats, n)}]))
    active = 0 if default is None else 1 + list(cats).index(default)
    return [dict(type="dropdown", buttons=buttons, active=active, x=0.0, y=1.18, xanchor="left",
                 yanchor="top", showactive=True)]


def _grid(df: pd.DataFrame, xmax: float, ymax: float, bx: float, by: float):
    xe, ye = np.arange(0, xmax + bx, bx), np.arange(0, ymax + by, by)
    x, y, w = df["equip_value"].to_numpy(), df["money_left"].to_numpy(), df["won"].to_numpy(float)
    n, _, _ = np.histogram2d(x, y, bins=[xe, ye])
    s, _, _ = np.histogram2d(x, y, bins=[xe, ye], weights=w)
    return xe, ye, n.T, s.T


def _bounds(d: pd.DataFrame):
    xmax = float(np.ceil(d["equip_value"].quantile(0.9995) / 1000) * 1000) + 1000
    ymax = float(np.ceil(d["money_left"].quantile(0.995) / 5000) * 5000)
    return xmax, ymax


def nonpistol(d: pd.DataFrame) -> pd.DataFrame:
    return d[~d["is_pistol"]] if "is_pistol" in d else d


def plot_density_plotly(d, cats: dict, default: str | None = None, bx=1000, by=1500) -> go.Figure:
    d = nonpistol(d)
    xmax, ymax = _bounds(d)
    fig = make_subplots(1, 2, subplot_titles=[f"{SIDE_LABEL[s]} (n={int((d.side == s).sum()):,})" for s in ("ct", "t")],
                        shared_yaxes=True, horizontal_spacing=0.04)
    for j, s in enumerate(("ct", "t"), 1):
        xe, ye, n, _ = _grid(d[d.side == s], xmax, ymax, bx, by)
        z = np.where(n > 0, np.log10(np.maximum(n, 1)), np.nan)
        fig.add_trace(go.Heatmap(x=xe[:-1] + bx / 2, y=ye[:-1] + by / 2, z=z, customdata=n, colorscale="Viridis",
                                 zmin=0, showscale=(j == 2), colorbar=dict(title="log10(rounds)"),
                                 hovertemplate="equip %{x:,.0f}<br>dinheiro restante %{y:,.0f}<br>rounds %{customdata:.0f}<extra></extra>"), 1, j)
        fig.update_xaxes(title_text="valor de equipamento após a compra ($)", row=1, col=j)
    fig.update_yaxes(title_text="dinheiro restante do time ($)", row=1, col=1)
    fig.update_layout(title="Dispersão de gasto: equipamento x saldo, por time-round (sem pistol)",
                      shapes=_boundary_shapes(cats, default), updatemenus=_method_menu(cats, default),
                      template="plotly_white", height=560, margin=dict(t=120))
    return fig


def plot_winrate_plotly(d, cats: dict, default: str | None = None, bx=1000, by=1500, min_count=15) -> go.Figure:
    d = nonpistol(d)
    xmax, ymax = _bounds(d)
    fig = make_subplots(1, 2, subplot_titles=[SIDE_LABEL[s] for s in ("ct", "t")], shared_yaxes=True,
                        horizontal_spacing=0.04)
    for j, s in enumerate(("ct", "t"), 1):
        xe, ye, n, w = _grid(d[d.side == s], xmax, ymax, bx, by)
        wr = np.where(n >= min_count, w / np.maximum(n, 1), np.nan)
        fig.add_trace(go.Heatmap(x=xe[:-1] + bx / 2, y=ye[:-1] + by / 2, z=wr, customdata=n, colorscale="RdBu",
                                 zmin=0.1, zmax=0.9, zmid=0.5, showscale=(j == 2), colorbar=dict(title="win rate"),
                                 hovertemplate="equip %{x:,.0f}<br>dinheiro restante %{y:,.0f}<br>win rate %{z:.1%}"
                                               "<br>rounds %{customdata:.0f}<extra></extra>"), 1, j)
        fig.update_xaxes(title_text="valor de equipamento após a compra ($)", row=1, col=j)
    fig.update_yaxes(title_text="dinheiro restante do time ($)", row=1, col=1)
    fig.update_layout(title=f"Win rate por célula equipamento x saldo (células com < {min_count} rounds omitidas)",
                      shapes=_boundary_shapes(cats, default), updatemenus=_method_menu(cats, default),
                      template="plotly_white", height=560, margin=dict(t=120))
    return fig


def _wilson(k, n, z=1.96):
    n = np.maximum(n, 1)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return c - h, c + h


def _hist_kde_data(x: np.ndarray, w: np.ndarray, hi: float, bin_w=1000, min_count=30):
    edges = np.arange(0, hi + bin_w, bin_w)
    n, _ = np.histogram(x, edges)
    k, _ = np.histogram(x, edges, weights=w)
    sil = 0.9 * min(x.std(), np.subtract(*np.percentile(x, [75, 25])) / 1.34) * len(x) ** -0.2
    grid, dens = _binned_kde(x, 0.5 * sil, hi)
    ctr = 0.5 * (edges[:-1] + edges[1:])
    ok = n >= min_count
    lo, up = _wilson(k, n)
    return dict(edges=edges, ctr=ctr, n=n, wr=np.where(ok, k / np.maximum(n, 1), np.nan),
                lo=np.where(ok, lo, np.nan), up=np.where(ok, up, np.nan), kde_x=grid, kde=dens, bw=0.5 * sil)


def plot_hist_kde_plotly(d, cats: dict, default: str | None = None) -> go.Figure:
    d = nonpistol(d)
    hi = float(np.ceil(d["equip_value"].max() / 1000) * 1000) + 1000
    fig = make_subplots(1, 2, specs=[[{"secondary_y": True}, {"secondary_y": True}]],
                        subplot_titles=[SIDE_LABEL[s] for s in ("ct", "t")], horizontal_spacing=0.08)
    for j, s in enumerate(("ct", "t"), 1):
        sub = d[d.side == s]
        h = _hist_kde_data(sub["equip_value"].to_numpy(float), sub["won"].to_numpy(float), hi)
        fig.add_trace(go.Bar(x=h["ctr"], y=h["n"] / h["n"].sum() / 1000, marker_color="rgba(120,144,156,0.55)",
                             name="histograma (densidade)", showlegend=(j == 1), legendgroup="h"), 1, j, secondary_y=False)
        fig.add_trace(go.Scatter(x=h["kde_x"], y=h["kde"], mode="lines", line=dict(color="#263238", width=2),
                                 name=f"KDE (bw={h['bw']:.0f})", showlegend=(j == 1), legendgroup="k"), 1, j, secondary_y=False)
        fig.add_trace(go.Scatter(x=h["ctr"], y=h["wr"], mode="lines+markers", line=dict(color="#d62728"),
                                 error_y=dict(type="data", symmetric=False, array=h["up"] - h["wr"],
                                              arrayminus=h["wr"] - h["lo"], thickness=1),
                                 name="win rate por faixa (IC 95%)", showlegend=(j == 1), legendgroup="w"), 1, j, secondary_y=True)
        fig.update_xaxes(title_text="valor de equipamento após a compra ($)", row=1, col=j)
        fig.update_yaxes(title_text="densidade", secondary_y=False, row=1, col=j)
        fig.update_yaxes(title_text="win rate", range=[0, 1], secondary_y=True, row=1, col=j)
    fig.update_layout(title="Equipamento: histograma + KDE, e win rate por faixa (sem pistol)",
                      shapes=_boundary_shapes(cats, default), updatemenus=_method_menu(cats, default),
                      template="plotly_white", height=560, margin=dict(t=120), bargap=0.02)
    return fig


# ---- matplotlib twins ---------------------------------------------------------------------------
def _mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _draw_cuts_mpl(ax, cats: dict, side: str, only=None):
    for i, (n, c) in enumerate(cats.items()):
        if only and n not in only:
            continue
        for k, x in enumerate(_cuts(c, side)):
            ax.axvline(x, color=METHOD_COLORS[i % len(METHOD_COLORS)], ls="--", lw=1.3, alpha=0.85,
                       label=n if k == 0 else None)


def mpl_hexbin(d, cats: dict, path, winrate=False, min_count=15, only=None):
    plt = _mpl()
    d = nonpistol(d)
    xmax, ymax = _bounds(d)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6), sharey=True, constrained_layout=True)
    for ax, s in zip(axes, ("ct", "t")):
        sub = d[d.side == s]
        kw = dict(gridsize=38, extent=(0, xmax, 0, ymax), mincnt=min_count if winrate else 1)
        if winrate:
            hb = ax.hexbin(sub["equip_value"], sub["money_left"], C=sub["won"].astype(float), reduce_C_function=np.mean,
                           cmap="RdBu", vmin=0.1, vmax=0.9, **kw)
        else:
            hb = ax.hexbin(sub["equip_value"], sub["money_left"], bins="log", cmap="viridis", **kw)
        _draw_cuts_mpl(ax, cats, s, only)
        ax.set_title(f"{SIDE_LABEL[s]} (n={len(sub):,})")
        ax.set_xlabel("valor de equipamento após a compra ($)")
        fig.colorbar(hb, ax=ax, label="win rate" if winrate else "log10(rounds)")
    axes[0].set_ylabel("dinheiro restante do time ($)")
    axes[0].legend(loc="upper right", fontsize=8, title="fronteiras")
    fig.suptitle("Win rate por hexágono" if winrate else "Densidade (hexbin): equipamento x saldo, sem pistol")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def mpl_hist_kde(d, cats: dict, path, only=None):
    plt = _mpl()
    d = nonpistol(d)
    hi = float(np.ceil(d["equip_value"].max() / 1000) * 1000) + 1000
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), constrained_layout=True)
    for ax, s in zip(axes, ("ct", "t")):
        sub = d[d.side == s]
        h = _hist_kde_data(sub["equip_value"].to_numpy(float), sub["won"].to_numpy(float), hi)
        ax.bar(h["ctr"], h["n"] / h["n"].sum() / 1000, width=1000, color="#90a4ae", alpha=0.6, label="histograma")
        ax.plot(h["kde_x"], h["kde"], color="#263238", lw=2, label=f"KDE (bw={h['bw']:.0f})")
        _draw_cuts_mpl(ax, cats, s, only)
        ax2 = ax.twinx()
        ax2.errorbar(h["ctr"], h["wr"], yerr=[h["wr"] - h["lo"], h["up"] - h["wr"]], color="#d62728", marker="o", ms=3,
                     lw=1, label="win rate (IC 95%)")
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("win rate")
        ax.set_title(SIDE_LABEL[s])
        ax.set_xlabel("valor de equipamento após a compra ($)")
        ax.set_ylabel("densidade")
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Equipamento: histograma + KDE e win rate por faixa (sem pistol)")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def save_all(d, cats: dict, outdir="data/reports/economy", default: str | None = None, only_png=None) -> list[Path]:
    """Write the 3 plotly HTML files and the 3 matplotlib PNGs; return their paths."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, fn in (("equip_vs_balance_density", plot_density_plotly), ("equip_vs_balance_winrate", plot_winrate_plotly),
                     ("equip_hist_kde_winrate", plot_hist_kde_plotly)):
        p = out / f"{name}.html"
        fn(d, cats, default).write_html(p, include_plotlyjs=True, full_html=True)
        paths.append(p)
    mpl_hexbin(d, cats, out / "equip_vs_balance_density.png", False, only=only_png)
    mpl_hexbin(d, cats, out / "equip_vs_balance_winrate.png", True, only=only_png)
    mpl_hist_kde(d, cats, out / "equip_hist_kde_winrate.png", only=only_png)
    paths += [out / "equip_vs_balance_density.png", out / "equip_vs_balance_winrate.png", out / "equip_hist_kde_winrate.png"]
    return paths
