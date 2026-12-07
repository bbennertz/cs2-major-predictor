"""Times: cabeçalho e forma, campanha no Major, elenco, pool de mapas, tendência de veto e forma recente."""

import plotly.graph_objects as go
import polars as pl
import streamlit as st

import team_data as td
import ui

st.set_page_config(page_title="Times - Hub CS2 Major", layout="wide")

ui.page_header("Times")

if not td.data_available():
    st.info(
        "Dados processados não encontrados em `data/processed/` (matches, maps, "
        "player_map_stats, vetoes). Rode a coleta do HLTV para ver esta página."
    )
    st.stop()

matches = td.load_matches()
maps = td.load_maps()
players = td.load_player_stats()
vetoes = td.load_vetoes()
asof = td.utc_now()
since = td.window_start(asof)
pool = td.map_names(maps)

names = {**dict(td.playoff_teams()), **td.team_names(matches)}
playoff = [t for t, _ in td.playoff_teams()]
all_ids = sorted(td.team_ids(matches), key=lambda t: names.get(t, str(t)).lower())

show_all = st.toggle("Mostrar todos os times", value=False, key="times_all")
options = all_ids if show_all else ([t for t in playoff if t in all_ids] or all_ids)
if not options:
    st.info("Nenhum time encontrado em `matches.parquet`.")
    st.stop()
team = st.selectbox(
    "Time", options=options, format_func=lambda t: names.get(t, f"Time {t}"), key="times_team",
)
name = names.get(team, f"Time {team}")
colour = ui.team_colours(list(names.values())).get(name, ui.PALETTE[0])

series = td.team_series(matches, team)
rec = td.record(series, since)
form = td.form_results(series)

# --- Cabeçalho ----------------------------------------------------------------------------------
st.header(name, anchor=False)
c1, c2, c3 = st.columns(3)
c1.metric("Séries nos últimos 3 meses", f"{rec['series_w']}-{rec['series_l']}",
          help="Vitórias-derrotas em séries, de {:%d/%m/%Y} até hoje (UTC).".format(since))
c2.metric("Mapas nos últimos 3 meses", f"{rec['maps_w']}-{rec['maps_l']}")
c3.metric("Forma (últimas 10 séries)", f"{sum(form)}-{len(form) - sum(form)}" if form else "-")

# --- Campanha no Major -------------------------------------------------------------------------
st.subheader("Campanha no PGL Major Singapore 2026")
camp = td.campaign(series)
if camp.is_empty():
    st.caption("Nenhuma série do Major registrada para este time.")
else:
    map_text = td.series_map_text(maps, team)
    rows = [
        {
            "Data (UTC)": d.strftime("%d/%m %H:%M"),
            "Fase": stage or "-",
            "Adversário": opp,
            "Placar": f"{tm}-{om}",
            "Resultado": "Vitória" if won else "Derrota",
            "Mapas": map_text.get(mid, "-"),
        }
        for mid, d, stage, opp, tm, om, won in camp.select(
            "match_id", "date", "stage", "opponent_name", "team_maps", "opp_maps", "won"
        ).rows()
    ]
    st.dataframe(pl.DataFrame(rows), hide_index=True, width="stretch")

# --- Elenco ------------------------------------------------------------------------------------
st.subheader(f"Elenco (último mapa e últimos {td.RECENT_MAPS} mapas)")
lineup = td.lineup_table(maps, players, team)
if lineup.is_empty():
    st.caption("Sem estatísticas de jogadores para este time.")
else:
    st.dataframe(
        lineup.select(
            pl.col("player_name").alias("Jogador"),
            pl.col("maps").alias("Mapas"),
            pl.col("rating").round(2).alias("Rating 3.0"),
            (pl.col("kast") * 100).round(1).alias("KAST (%)"),
            pl.col("adr").round(1).alias("ADR"),
            pl.col("kd").round(2).alias("K/D"),
        ),
        hide_index=True,
        width="stretch",
    )
    hist = td.player_rating_history(maps, players, team, lineup["player_id"].to_list())
    fig = go.Figure()
    for i, pname in enumerate(lineup["player_name"].to_list()):
        h = hist.filter(pl.col("player_name") == pname)
        fig.add_trace(go.Scatter(
            x=h["date"].to_list(), y=h["rating"].to_list(), mode="lines+markers",
            name=pname, line=dict(color=ui.PALETTE[i % len(ui.PALETTE)], width=2),
            marker=dict(size=5),
        ))
    fig.update_layout(
        height=300, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor=ui.BG_TRANSPARENT,
        plot_bgcolor=ui.BG_TRANSPARENT, font=dict(color="#E6EDF3"),
        title=dict(text="Rating 3.0 por mapa", font=dict(size=14)),
        yaxis=dict(title="Rating 3.0", gridcolor=ui.GRID), xaxis=dict(gridcolor=ui.GRID),
        legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig, width="stretch")

# --- Pool de mapas -----------------------------------------------------------------------------
st.subheader("Pool de mapas (últimos 3 meses)")
pool_df = td.map_pool(maps, team, pool, since)
has_sides = all(c in maps.columns for c in td.SIDE_ROUND_COLS)
if pool_df["played"].sum() == 0:
    st.caption("Nenhum mapa jogado nos últimos 3 meses.")
else:
    labels = pool_df["mapa"].to_list()
    wr = [w if w is not None else 0.0 for w in pool_df["win_rate"].to_list()]
    played = pool_df["played"].to_list()
    rare = pool_df["rare"].to_list()
    bar_colours = ["#90A4AE" if r else colour for r in rare]
    fig = go.Figure(go.Bar(
        x=labels, y=wr, marker_color=bar_colours,
        text=[f"{p} jog." for p in played], textposition="outside",
        hovertemplate="%{x}: %{y:.0%}<extra></extra>",
    ))
    fig.update_layout(
        height=320, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor=ui.BG_TRANSPARENT,
        plot_bgcolor=ui.BG_TRANSPARENT, font=dict(color="#E6EDF3"),
        title=dict(text="Taxa de vitória por mapa (cinza = pouco jogado)", font=dict(size=14)),
        yaxis=dict(tickformat=".0%", range=[0, 1.15], gridcolor=ui.GRID),
        xaxis=dict(gridcolor=ui.GRID),
    )
    st.plotly_chart(fig, width="stretch")

    cols = [
        pl.col("mapa").alias("Mapa"),
        pl.col("played").alias("Jogados"),
        pl.col("wins").alias("Vitórias"),
        (pl.col("win_rate") * 100).round(1).alias("Vitória (%)"),
    ]
    if has_sides:
        cols += [
            (pl.col("ct_win_rate") * 100).round(1).alias("Rounds CT (%)"),
            (pl.col("t_win_rate") * 100).round(1).alias("Rounds T (%)"),
        ]
    st.dataframe(pool_df.select(cols), hide_index=True, width="stretch")

    rare_names = pool_df.filter(pl.col("rare") & (pl.col("played") > 0))["mapa"].to_list()
    never = pool_df.filter(pl.col("played") == 0)["mapa"].to_list()
    if rare_names:
        st.caption(f"Pouco jogados (até {td.RARE_MAP_MAX} mapas): {', '.join(rare_names)}.")
    if never:
        st.caption(f"Não jogados nos últimos 3 meses: {', '.join(never)}.")

# --- Tendência de veto -------------------------------------------------------------------------
st.subheader("Tendência de veto")
prof = td.veto_profile(vetoes, matches, team, asof, pool)
summary = td.veto_summary(prof)
if prof["n_series"] == 0 or summary is None:
    st.caption("Sem histórico de veto suficiente para este time.")
else:
    st.markdown(f"**{summary}.** Base: {prof['n_series']} séries, com peso por recência "
                f"(meia-vida de {td.VETO_HALF_LIFE_DAYS:.0f} dias).")
    labels = [td.pretty_map(m) for m in pool]
    fig = go.Figure()
    fig.add_trace(go.Bar(name="Ban", x=labels, y=[prof["ban"][m] for m in pool],
                         marker_color="#E57373"))
    fig.add_trace(go.Bar(name="Pick", x=labels, y=[prof["pick"][m] for m in pool],
                         marker_color="#81C784"))
    fig.add_trace(go.Bar(name="Primeiro ban", x=labels, y=[prof["first_ban"][m] for m in pool],
                         marker_color="#FFB74D"))
    fig.update_layout(
        barmode="group", height=320, margin=dict(l=10, r=10, t=30, b=10),
        paper_bgcolor=ui.BG_TRANSPARENT, plot_bgcolor=ui.BG_TRANSPARENT,
        font=dict(color="#E6EDF3"), yaxis=dict(tickformat=".0%", gridcolor=ui.GRID),
        xaxis=dict(gridcolor=ui.GRID), legend=dict(orientation="h", y=-0.2),
    )
    st.plotly_chart(fig, width="stretch")
    st.caption("Ban e pick: parcela (com peso) das séries em que o time baniu/escolheu o mapa. "
               "Primeiro ban: parcela das séries em que o primeiro ban do time foi o mapa.")

# --- Forma recente -----------------------------------------------------------------------------
st.subheader(f"Forma recente (últimas {td.RECENT_SERIES} séries)")
recent = series.tail(td.RECENT_SERIES)
if recent.is_empty():
    st.caption("Sem séries registradas.")
else:
    res_rows = recent.select("date", "opponent_name", "team_maps", "opp_maps", "won", "event_name").rows()
    won_flags = [r[4] for r in res_rows]
    fig = go.Figure(go.Scatter(
        x=list(range(1, len(res_rows) + 1)),
        y=[0] * len(res_rows),
        mode="markers+text",
        text=["V" if w else "D" for w in won_flags],
        textposition="middle center",
        textfont=dict(color="#0E1117", size=13),
        marker=dict(size=38, color=["#81C784" if w else "#E57373" for w in won_flags]),
        customdata=[[r[0].strftime("%d/%m/%Y"), r[1], f"{r[2]}-{r[3]}", r[5]] for r in res_rows],
        hovertemplate="%{customdata[0]} vs %{customdata[1]}<br>%{customdata[2]} (%{customdata[3]})"
                      "<extra></extra>",
    ))
    fig.update_layout(
        height=160, margin=dict(l=10, r=10, t=10, b=10), paper_bgcolor=ui.BG_TRANSPARENT,
        plot_bgcolor=ui.BG_TRANSPARENT, font=dict(color="#E6EDF3"),
        xaxis=dict(title="Séries (da mais antiga para a mais recente)", showgrid=False,
                   dtick=1, range=[0.4, len(res_rows) + 0.6]),
        yaxis=dict(visible=False, range=[-1, 1]),
    )
    st.plotly_chart(fig, width="stretch")
    st.dataframe(
        pl.DataFrame([
            {"Data": r[0].strftime("%d/%m/%Y"), "Adversário": r[1], "Placar": f"{r[2]}-{r[3]}",
             "Resultado": "Vitória" if r[4] else "Derrota", "Evento": r[5]}
            for r in res_rows
        ]),
        hide_index=True, width="stretch",
    )
