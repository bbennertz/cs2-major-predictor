"""Shared UI helpers: colours, data badge, bracket and evolution figures, placeholder pages."""

from __future__ import annotations

import plotly.graph_objects as go
import polars as pl
import streamlit as st

import data

# Colour-blind-aware categorical palette tuned for a dark background.
PALETTE = [
    "#4FC3F7",  # light blue
    "#FFB74D",  # orange
    "#81C784",  # green
    "#E57373",  # red
    "#BA68C8",  # purple
    "#4DD0E1",  # cyan
    "#FFF176",  # yellow
    "#F06292",  # pink
    "#A1887F",  # brown
    "#90A4AE",  # blue grey
]

BG_TRANSPARENT = "rgba(0,0,0,0)"
GRID = "rgba(255,255,255,0.08)"


def team_colours(names: list[str]) -> dict[str, str]:
    """One colour per team, stable across pages (assigned by sorted display name)."""
    return {n: PALETTE[i % len(PALETTE)] for i, n in enumerate(sorted(set(names)))}


def all_team_colours() -> dict[str, str]:
    """Colour map over every team in the bracket history (use this on every page)."""
    return team_colours(data.bracket_history()["team_name"].unique().to_list())


def _rgba(hex_colour: str, alpha: float) -> str:
    h = hex_colour.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def data_badge() -> None:
    """Visible warning when the hub is showing mock data instead of real snapshots."""
    if (data.bracket_source() == "mock" or data.series_source() == "mock"
            or data.pairwise_source() == "mock"):
        st.warning(
            "Dados de exemplo: ainda não há snapshots reais em `data/predictions/` "
            "(bracket, series ou pairwise). Os números abaixo são fictícios, gerados por um "
            "modelo de força latente, e não devem ser lidos como previsões.",
            icon=None,
        )


def page_header(title: str) -> None:
    st.title(title)
    data_badge()


def snapshot_caption(latest: pl.DataFrame) -> None:
    """One-line caption with the latest snapshot time and trigger."""
    ts = latest["generated_at"][0]
    trigger = latest["trigger"][0]
    st.caption(f"Último snapshot: {data.format_utc(ts)} · gatilho: {trigger}")


def bracket_figure(
    cfg,
    probs: dict[int, dict[str, float]],
    baseline: dict[int, dict[str, float]],
    dists: dict,
    results: dict[str, int],
    locked: dict[str, int],
    names: dict[int, str],
    colours: dict[str, str],
    highlight: int | None = None,
    selected: str | None = None,
) -> go.Figure:
    """Draw the 8-team bracket (QF -> SF -> Final + 3rd place) for a scenario.

    QF cards show each team's P(semi)/P(final)/P(title) and the change vs the baseline. SF, final
    and third-place cards list the likeliest occupants. Decided matches (forced or official) mark
    the winner. Invisible markers on each card carry ``customdata = "SLOT|team_id"`` so a click
    selects the match. ``highlight`` outlines the path of one team; ``selected`` outlines a match.
    """
    qf = [m for m in cfg.matches if m.stage == "qf"]
    sf = [m for m in cfg.matches if m.stage == "sf"]
    fin = next((m for m in cfg.matches if m.stage == "final"), None)
    third = next((m for m in cfg.matches if m.stage == "third"), None)

    qf_x, sf_x, fin_x = 0.0, 1.45, 2.9
    half_w = 0.49
    card_h = 0.84
    big_h = 1.6
    match_y = [9.0, 6.0, 3.0, 0.0]
    team_dy = 0.5
    GREEN, RED = "#81C784", "#E57373"

    def nm(t: int) -> str:
        return names.get(int(t), f"Time {t}")

    def col(t: int) -> str:
        return colours.get(nm(t), "#90A4AE")

    def tag(t: int, extra: str = "", bold: bool = True) -> str:
        n = f"<b>{nm(t)}</b>" if bold else nm(t)
        return f"<span style='color:{col(t)}'>{n}</span>{extra}"

    def top(d: dict[int, float], k: int = 2) -> str:
        items = sorted(d.items(), key=lambda kv: -kv[1])
        items = [(t, v) for t, v in items if v > 0.0005][:k]
        if len(items) == 1 and items[0][1] > 0.999:
            return tag(items[0][0])
        return " · ".join(tag(t, f" {v:.0%}", bold=False) for t, v in items)

    fig = go.Figure()
    shapes: list[dict] = []
    annotations: list[dict] = []

    def card(x, y, colour, h=card_h, dashed=False, width=1.5, alpha=0.14, line_alpha=1.0):
        if width > 3:  # glow behind highlighted cards
            shapes.append(dict(type="rect", x0=x - half_w - 0.03, x1=x + half_w + 0.03,
                               y0=y - h / 2 - 0.05, y1=y + h / 2 + 0.05,
                               line=dict(color=_rgba(colour, 0.35), width=width + 5),
                               fillcolor="rgba(0,0,0,0)", layer="below"))
        shapes.append(dict(type="rect", x0=x - half_w, x1=x + half_w, y0=y - h / 2, y1=y + h / 2,
                           line=dict(color=_rgba(colour, line_alpha), width=width,
                                     dash="dash" if dashed else "solid"),
                           fillcolor=_rgba(colour, alpha), layer="below"))

    def line(x0, y0, x1, y1):
        shapes.append(dict(type="line", x0=x0, x1=x1, y0=y0, y1=y1,
                           line=dict(color="rgba(200,200,200,0.45)", width=1.5)))

    def text(x, y, html, size=11):
        annotations.append(dict(x=x, y=y, text=html, showarrow=False,
                                font=dict(size=size, color="#E6EDF3"), align="center"))

    hx, hy, htext, hcd = [], [], [], []

    def point(x, y, hover, cd):
        hx.append(x); hy.append(y); htext.append(hover); hcd.append(cd)

    def sel_box(x, y0, y1):
        shapes.append(dict(type="rect", x0=x - half_w - 0.06, x1=x + half_w + 0.06, y0=y0, y1=y1,
                           line=dict(color="#FFFFFF", width=2, dash="dot"),
                           fillcolor="rgba(0,0,0,0)", layer="above"))

    def hl_p(m) -> float:
        if highlight is None:
            return 0.0
        d = dists[m.id]
        return d.da.get(highlight, 0.0) + d.db.get(highlight, 0.0)

    # Quarterfinals.
    for i, m in enumerate(qf):
        yc = match_y[i]
        winner = results.get(m.id)
        for t, y in ((m.a, yc + team_dy), (m.b, yc - team_dy)):
            t = int(t)
            colour = col(t)
            lost = winner is not None and winner != t
            is_hl = highlight == t
            card(qf_x, y, colour, width=4.5 if is_hl else (3 if winner == t else 1.5),
                 alpha=0.05 if lost else 0.14, line_alpha=0.35 if lost else 1.0)
            r = probs.get(t)
            mark = "✓ " if winner == t else ""
            official = " (oficial)" if m.id in locked and winner == t else ""
            if r is None:
                text(qf_x, y, f"<b>{nm(t)}</b><br>sem dados")
                continue
            dlt = 100 * (r["p_champion"] - baseline.get(t, r)["p_champion"])
            dtxt = ""
            if abs(dlt) >= 0.05:
                dtxt = f" <span style='color:{GREEN if dlt > 0 else RED}'>({dlt:+.1f}pp)</span>"
            text(qf_x, y, f"{mark}<b>{nm(t)}</b>{official}<br>Semi {r['p_sf']:.0%} · Final "
                          f"{r['p_final']:.0%}<br>Título {r['p_champion']:.0%}{dtxt}")
            point(qf_x, y,
                  f"<b>{nm(t)}</b> ({m.id})<br>P(semi) {r['p_sf']:.1%}<br>P(final) {r['p_final']:.1%}"
                  f"<br>P(título) {r['p_champion']:.1%}<br>P(3º lugar) {r['p_third']:.1%}"
                  f"<br><i>clique para detalhar</i>", f"{m.id}|{t}")
        m1 = (qf_x + half_w + sf_x - half_w) / 2
        line(qf_x + half_w, yc, m1, yc)
        if selected == m.id:
            sel_box(qf_x, yc - team_dy - card_h / 2 - 0.08, yc + team_dy + card_h / 2 + 0.08)

    m1 = (qf_x + half_w + sf_x - half_w) / 2
    sf_mid = []
    for j, m in enumerate(sf):
        y_top, y_bot = match_y[2 * j], match_y[2 * j + 1]
        ymid = (y_top + y_bot) / 2
        sf_mid.append(ymid)
        line(m1, y_top, m1, y_bot)
        line(m1, ymid, sf_x - half_w, ymid)
        d = dists[m.id]
        p_hl = hl_p(m)
        card(sf_x, ymid, col(highlight) if p_hl > 0 else "#90A4AE", h=big_h,
             width=4.5 if p_hl > 0 else (3 if m.id in results else 1.5))
        body = f"<b>Semifinal {j + 1}</b><br>{top(d.da)}<br>vs<br>{top(d.db)}"
        if m.id in results:
            body += f"<br>✓ {tag(results[m.id])}"
        if p_hl > 0:
            body += f"<br>▶ {tag(highlight, f' {p_hl:.0%}', bold=False)}"
        text(sf_x, ymid, body, size=10)
        point(sf_x, ymid, f"<b>{m.id}</b><br>clique para detalhar", f"{m.id}|")
        if selected == m.id:
            sel_box(sf_x, ymid - big_h / 2 - 0.08, ymid + big_h / 2 + 0.08)

    final_y = (sf_mid[0] + sf_mid[1]) / 2 if len(sf_mid) == 2 else 4.5
    if fin is not None:
        m2 = (sf_x + half_w + fin_x - half_w) / 2
        line(sf_x + half_w, sf_mid[0], m2, sf_mid[0])
        line(sf_x + half_w, sf_mid[1], m2, sf_mid[1])
        line(m2, sf_mid[0], m2, sf_mid[1])
        line(m2, final_y, fin_x - half_w, final_y)
        p_hl = hl_p(fin)
        card(fin_x, final_y, col(highlight) if p_hl > 0 else "#FFD54F", h=big_h,
             width=4.5 if p_hl > 0 else 1.5)
        champs = {t: r["p_champion"] for t, r in probs.items()}
        body = f"<b>Final (Bo{fin.best_of})</b><br>Campeão:<br>{top(champs, 3)}"
        if fin.id in results:
            body = f"<b>Final (Bo{fin.best_of})</b><br>✓ campeão<br>{tag(results[fin.id])}"
        if p_hl > 0:
            body += f"<br>▶ {tag(highlight, f' {p_hl:.0%}', bold=False)}"
        text(fin_x, final_y, body, size=10)
        point(fin_x, final_y, "<b>Final</b><br>clique para detalhar", f"{fin.id}|")
        if selected == fin.id:
            sel_box(fin_x, final_y - big_h / 2 - 0.08, final_y + big_h / 2 + 0.08)
    if third is not None:
        third_y = final_y - 3.0
        p_hl = hl_p(third)
        card(fin_x, third_y, col(highlight) if p_hl > 0 else "#90A4AE", h=big_h, dashed=True,
             width=4.5 if p_hl > 0 else 1.5)
        thirds = {t: r["p_third"] for t, r in probs.items()}
        body = f"<b>Disputa de 3º lugar</b><br>{top(thirds, 3)}"
        if third.id in results:
            body = f"<b>Disputa de 3º lugar</b><br>✓ {tag(results[third.id])}"
        if p_hl > 0:
            body += f"<br>▶ {tag(highlight, f' {p_hl:.0%}', bold=False)}"
        text(fin_x, third_y, body, size=10)
        point(fin_x, third_y, "<b>3º lugar</b><br>clique para detalhar", f"{third.id}|")
        if selected == third.id:
            sel_box(fin_x, third_y - big_h / 2 - 0.08, third_y + big_h / 2 + 0.08)

    for x, label in ((qf_x, "Quartas (Bo3)"), (sf_x, "Semifinais (Bo3)"), (fin_x, "Final (Bo5)")):
        text(x, 10.35, f"<b>{label}</b>", size=12)

    fig.add_trace(
        go.Scatter(
            x=hx, y=hy, mode="markers", marker=dict(size=44, opacity=0),
            selected=dict(marker=dict(opacity=0)), unselected=dict(marker=dict(opacity=0)),
            hovertext=htext, hoverinfo="text", customdata=hcd, showlegend=False,
        )
    )
    fig.update_layout(
        shapes=shapes, annotations=annotations, template="plotly_dark",
        paper_bgcolor=BG_TRANSPARENT, plot_bgcolor=BG_TRANSPARENT,
        xaxis=dict(range=[-0.6, 3.5], visible=False, fixedrange=True),
        yaxis=dict(range=[-1.4, 10.8], visible=False, fixedrange=True),
        height=780, margin=dict(l=10, r=10, t=10, b=10), showlegend=False,
        clickmode="event+select", dragmode=False,
    )
    return fig


def evolution_figure(
    hist: pl.DataFrame, colours: dict[str, str], selected_ts=None
) -> go.Figure:
    """P(title) per team over snapshots; ``selected_ts`` marks the snapshot shown on the page."""
    fig = go.Figure()
    last = hist.filter(pl.col("generated_at") == pl.col("generated_at").max())
    order = last.sort("p_champion", descending=True)["team_name"].to_list()
    for name in order:
        sub = hist.filter(pl.col("team_name") == name).sort("generated_at")
        fig.add_trace(
            go.Scatter(
                x=sub["generated_at"].to_list(), y=(sub["p_champion"] * 100).to_list(),
                mode="lines+markers", name=name,
                line=dict(color=colours.get(name, "#90A4AE"), width=2.5), marker=dict(size=7),
                customdata=sub["trigger"].to_list(),
                hovertemplate=(f"<b>{name}</b><br>%{{x|%Y-%m-%d %H:%M}} UTC<br>"
                               "P(título) %{y:.1f}%<br>gatilho: %{customdata}<extra></extra>"),
            )
        )
    snaps = hist.select("generated_at", "trigger").unique("generated_at").sort("generated_at")
    shapes, annotations = [], []
    for ts, trigger in snaps.iter_rows():
        is_sel = selected_ts is not None and ts == selected_ts
        shapes.append(dict(type="line", x0=ts, x1=ts, yref="paper", y0=0, y1=1,
                           line=dict(dash="solid" if is_sel else "dot",
                                     color="#FFD54F" if is_sel else "rgba(230,237,243,0.35)",
                                     width=3 if is_sel else 1)))
        annotations.append(dict(x=ts, xref="x", y=1.0, yref="paper",
                                text=("▶ " if is_sel else "") + trigger, showarrow=False,
                                textangle=-25, xanchor="left", yanchor="bottom",
                                font=dict(size=10, color="#FFD54F" if is_sel else "#B0BEC5")))
    fig.update_layout(
        shapes=shapes, annotations=annotations, template="plotly_dark",
        paper_bgcolor=BG_TRANSPARENT, plot_bgcolor=BG_TRANSPARENT, height=460,
        margin=dict(l=10, r=10, t=90, b=10),
        xaxis=dict(title="snapshot (UTC)", gridcolor=GRID),
        yaxis=dict(title="P(título) %", gridcolor=GRID, rangemode="tozero"),
        legend=dict(orientation="h", yanchor="bottom", y=-0.3, xanchor="left", x=0),
        hovermode="closest",
    )
    return fig


def delta_figure(rows: list[tuple[str, float]]) -> go.Figure:
    """Horizontal bars of the change in P(title) (pp) vs the baseline, green up / red down."""
    rows = sorted(rows, key=lambda r: r[1])
    fig = go.Figure(
        go.Bar(
            x=[v for _, v in rows], y=[n for n, _ in rows], orientation="h",
            marker_color=["#81C784" if v >= 0 else "#E57373" for _, v in rows],
            text=[f"{v:+.1f}" for _, v in rows], textposition="outside",
            hovertemplate="%{y}: %{x:+.2f} pp<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG_TRANSPARENT, plot_bgcolor=BG_TRANSPARENT,
        height=300, margin=dict(l=10, r=30, t=30, b=10),
        title=dict(text="Δ P(título) vs modelo (p.p.)", font=dict(size=13)),
        xaxis=dict(gridcolor=GRID, zeroline=True, zerolinecolor="rgba(255,255,255,0.4)"),
    )
    return fig


def score_figure(scores: dict[str, float], name_a: str, name_b: str, col_a: str, col_b: str) -> go.Figure:
    """Series score distribution; bars coloured by the winning team (score is A-B)."""
    labels = list(scores)
    colours = [col_a if int(k[0]) > int(k[2]) else col_b for k in labels]
    fig = go.Figure(
        go.Bar(
            x=labels, y=[scores[k] * 100 for k in labels], marker_color=colours,
            text=[f"{scores[k]:.1%}" for k in labels], textposition="outside",
            hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
        )
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG_TRANSPARENT, plot_bgcolor=BG_TRANSPARENT,
        height=320, margin=dict(l=10, r=10, t=40, b=10),
        title=dict(text=f"Placar da série ({name_a} – {name_b})", font=dict(size=13)),
        yaxis=dict(title="%", gridcolor=GRID, rangemode="tozero"),
        xaxis=dict(type="category"),
    )
    return fig


def maps_figure(maps: list[dict], name_a: str, name_b: str, col_a: str) -> go.Figure:
    """Per map: P(map played) and P(A wins the map)."""
    maps = sorted(maps, key=lambda m: -(m.get("p_played") or 0))
    fig = go.Figure()
    fig.add_bar(name="P(mapa jogado)", x=[m["map"] for m in maps],
                y=[(m.get("p_played") or 0) * 100 for m in maps], marker_color="#90A4AE",
                hovertemplate="%{x}: jogado em %{y:.1f}%<extra></extra>")
    fig.add_bar(name=f"P({name_a} vence o mapa)", x=[m["map"] for m in maps],
                y=[m["p_a_map"] * 100 for m in maps], marker_color=col_a,
                hovertemplate="%{x}: " + name_a + " vence %{y:.1f}%<extra></extra>")
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG_TRANSPARENT, plot_bgcolor=BG_TRANSPARENT,
        barmode="group", height=320, margin=dict(l=10, r=10, t=40, b=10),
        title=dict(text=f"Mapas prováveis ({name_a} vs {name_b})", font=dict(size=13)),
        yaxis=dict(title="%", gridcolor=GRID, range=[0, 100]),
        legend=dict(orientation="h", y=-0.2),
    )
    return fig


def matrix_figure(labels: list[str], z: list[list[float | None]], best_of: int) -> go.Figure:
    """Heatmap of P(row team beats column team) in a Bo``best_of`` series."""
    text = [["" if v is None else f"{v:.0%}" for v in row] for row in z]
    fig = go.Figure(
        go.Heatmap(
            z=[[None if v is None else v * 100 for v in row] for row in z], x=labels, y=labels,
            text=text, texttemplate="%{text}", zmin=0, zmax=100, zmid=50, colorscale="RdYlGn",
            hovertemplate="%{y} vence %{x}: %{z:.1f}%<extra></extra>",
            colorbar=dict(title="%"),
        )
    )
    fig.update_layout(
        template="plotly_dark", paper_bgcolor=BG_TRANSPARENT, plot_bgcolor=BG_TRANSPARENT,
        height=560, margin=dict(l=10, r=10, t=30, b=10),
        title=dict(text=f"P(linha vence coluna), Bo{best_of}", font=dict(size=13)),
        yaxis=dict(autorange="reversed"), xaxis=dict(side="top"),
    )
    return fig


def placeholder_page(title: str, description: str, planned: list[str]) -> None:
    """Standard 'em construção' page: what will live here and what is planned."""
    page_header(title)
    st.info("Em construção. Esta página ainda não tem conteúdo.")
    st.markdown(description)
    st.markdown("**Previsto para esta página:**")
    for item in planned:
        st.markdown(f"- {item}")
